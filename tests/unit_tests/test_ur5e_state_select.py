# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for UR5eStateSelect, which narrows the 22-D rot6d state to 14-D.

The property that matters most is train/serve symmetry: the transform lives in
``data_transforms.inputs``, so the training dataloader and
``create_trained_policy`` must both apply it. A regression that moved it
elsewhere would normalize one layout and serve another -- a mismatch only
visible on hardware.
"""

import numpy as np
import pytest

from rlinf.models.embodiment.openpi.dataconfig.ur5e_dataconfig import (
    UR5E_DROPPED_STATE_INDICES,
    UR5E_RAW_STATE_DIM,
    UR5E_ROT6D_STATE_DIM,
    UR5E_SELECTED_STATE_DIM,
    UR5eStateRot6d,
    UR5eStateSelect,
)

# Physical layout of the 22-D rot6d state, for readable assertions.
GRIP, FORCE = 0, slice(1, 7)
XYZ, ROT6D = slice(7, 10), slice(10, 16)
VXYZ, WX, WY, WZ = slice(16, 19), 19, 20, 21


def _rot6d_state(seed: int = 0) -> np.ndarray:
    """A 22-D state with every channel distinct, so misindexing is visible."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=UR5E_ROT6D_STATE_DIM).astype(np.float32)


class TestDimensions:
    def test_constants_agree(self):
        assert UR5E_SELECTED_STATE_DIM == UR5E_ROT6D_STATE_DIM - len(
            UR5E_DROPPED_STATE_INDICES
        )
        assert UR5E_SELECTED_STATE_DIM == 14

    def test_narrows_22_to_14(self):
        out = UR5eStateSelect()({"observation/state": _rot6d_state()})
        assert out["observation/state"].shape == (UR5E_SELECTED_STATE_DIM,)

    def test_batched(self):
        state = np.stack([_rot6d_state(i) for i in range(5)])
        out = UR5eStateSelect()({"observation/state": state})
        assert out["observation/state"].shape == (5, UR5E_SELECTED_STATE_DIM)

    def test_chains_from_raw_19d(self):
        raw = np.arange(UR5E_RAW_STATE_DIM, dtype=np.float32)
        data = UR5eStateSelect()(UR5eStateRot6d()({"observation/state": raw}))
        assert data["observation/state"].shape == (UR5E_SELECTED_STATE_DIM,)


class TestChannelSelection:
    def test_keeps_the_right_physical_channels(self):
        state = _rot6d_state()
        out = UR5eStateSelect()({"observation/state": state.copy()})[
            "observation/state"
        ]

        assert out[0] == state[GRIP]
        np.testing.assert_array_equal(out[1:4], state[XYZ])
        np.testing.assert_array_equal(out[4:10], state[ROT6D])
        np.testing.assert_array_equal(out[10:13], state[VXYZ])
        assert out[13] == state[WZ], "wz must survive: it tracks the commanded yaw"

    def test_drops_force_and_locked_angular_velocity(self):
        state = _rot6d_state()
        # Make the dropped channels unmistakable.
        state[FORCE] = 999.0
        state[WX] = 888.0
        state[WY] = 777.0

        out = UR5eStateSelect()({"observation/state": state})["observation/state"]
        assert 999.0 not in out
        assert 888.0 not in out
        assert 777.0 not in out

    def test_dropped_indices_are_force_and_wx_wy(self):
        assert set(UR5E_DROPPED_STATE_INDICES) == {1, 2, 3, 4, 5, 6, WX, WY}

    def test_custom_drop_indices(self):
        state = _rot6d_state()
        out = UR5eStateSelect(drop_indices=(0,))({"observation/state": state.copy()})
        assert out["observation/state"].shape == (UR5E_ROT6D_STATE_DIM - 1,)
        np.testing.assert_array_equal(out["observation/state"], state[1:])

    def test_empty_drop_indices_is_passthrough(self):
        state = _rot6d_state()
        out = UR5eStateSelect(drop_indices=())({"observation/state": state.copy()})
        np.testing.assert_array_equal(out["observation/state"], state)


class TestRobustness:
    def test_idempotent(self):
        once = UR5eStateSelect()({"observation/state": _rot6d_state()})
        twice = UR5eStateSelect()({"observation/state": once["observation/state"]})
        np.testing.assert_array_equal(
            twice["observation/state"], once["observation/state"]
        )

    def test_missing_state_passes_through(self):
        data = {"prompt": "pull out the peg"}
        assert UR5eStateSelect()(data) == data

    @pytest.mark.parametrize("width", [19, 25, 32])
    def test_rejects_unexpected_width(self, width):
        with pytest.raises(ValueError, match="rot6d-encoded"):
            UR5eStateSelect()({"observation/state": np.zeros(width, dtype=np.float32)})

    def test_preserves_other_keys(self):
        data = {
            "observation/state": _rot6d_state(),
            "actions": np.ones(7, dtype=np.float32),
            "prompt": "pull out the peg",
        }
        out = UR5eStateSelect()(data)
        assert out["prompt"] == "pull out the peg"
        np.testing.assert_array_equal(out["actions"], np.ones(7, dtype=np.float32))


class TestChainAcceptsEitherEntryWidth:
    """The chain runs on live 19-D observations and on stored 14-D frames alike.

    ``CollectEpisodeWrapper._transform_state_for_storage`` applies this same pair
    of transforms before writing frames, so a dataset read back through
    ``data_transforms.inputs`` enters the chain already selected. Both transforms
    must pass that width through, otherwise offline training and norm-stats
    computation fail on the collector's own recordings -- and because
    ``UR5eStateRot6d`` runs *first*, it is the one that has to tolerate 14-D.
    """

    @staticmethod
    def _chain(state: np.ndarray) -> np.ndarray:
        data = {"observation/state": state}
        for transform in (UR5eStateRot6d(), UR5eStateSelect()):
            data = transform(data)
        return data["observation/state"]

    def test_raw_19d_is_encoded_and_narrowed(self):
        raw = np.arange(UR5E_RAW_STATE_DIM, dtype=np.float32)
        assert self._chain(raw).shape == (UR5E_SELECTED_STATE_DIM,)

    def test_stored_14d_passes_through_unchanged(self):
        stored = self._chain(np.arange(UR5E_RAW_STATE_DIM, dtype=np.float32))
        np.testing.assert_array_equal(self._chain(stored.copy()), stored)

    def test_chain_is_idempotent(self):
        raw = np.arange(UR5E_RAW_STATE_DIM, dtype=np.float32)
        once = self._chain(raw)
        np.testing.assert_array_equal(self._chain(self._chain(once.copy())), once)

    def test_batched_stored_state_passes_through(self):
        stored = np.stack([self._chain(_rot6d_state(i).copy()) for i in range(4)])
        np.testing.assert_array_equal(self._chain(stored.copy()), stored)

    def test_rot6d_accepts_selected_width(self):
        state = np.arange(UR5E_SELECTED_STATE_DIM, dtype=np.float32)
        out = UR5eStateRot6d()({"observation/state": state.copy()})
        np.testing.assert_array_equal(out["observation/state"], state)

    @pytest.mark.parametrize("width", [7, 13, 25, 32])
    def test_rot6d_still_rejects_foreign_widths(self, width):
        """A 25-D joint-layout state must not be silently reinterpreted."""
        with pytest.raises(ValueError, match="channel-selected"):
            UR5eStateRot6d()({"observation/state": np.zeros(width, dtype=np.float32)})

    def test_selected_width_equal_to_raw_width_still_converts(self):
        """When drop_indices makes the widths collide, converting wins.

        ``drop_indices`` of length 3 leaves a 19-D selected state, identical in
        width to a raw one. A raw state is the only reading that can be acted
        on, so the pass-through must not swallow it.
        """
        raw = np.zeros(UR5E_RAW_STATE_DIM, dtype=np.float32)
        raw[10:13] = [1.976, -2.442, 0.008]
        out = UR5eStateRot6d(selected_state_dim=UR5E_RAW_STATE_DIM)(
            {"observation/state": raw}
        )
        assert out["observation/state"].shape == (UR5E_ROT6D_STATE_DIM,)
