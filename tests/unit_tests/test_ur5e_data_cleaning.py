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

"""Unit tests for UR5e data cleaning and dataconfig transformations.

Verifies the three critical fixes:
  1. rotvec → rot6d conversion removes ±π sign ambiguity
  2. Gripper forward-fill converts stateful dead zone to explicit commands
  3. trim_idle_boundary drops bracketing zero-action frames
"""

import numpy as np
import pytest

from rlinf.data.postprocess import (
    clean_ur5e_episode,
    forward_fill_gripper,
    trim_idle_boundary,
)


class TestRotvecToRot6d:
    """Verify that rot6d conversion removes the ±π sign flip."""

    def test_opposite_rotvecs_produce_same_rot6d(self):
        """rotvec and -rotvec (scaled to 2π - θ) both map to the same rot6d."""
        pytest.importorskip("openpi", reason="OpenPi not installed in this venv")
        from rlinf.utils.rot6d import rotvec_to_rot6d

        # A rotvec at |θ| ~ π, the unstable region UR5e wrist poses land in.
        rotvec_a = np.array([1.976, -2.442, 0.008], dtype=np.float32)
        # The other axis-angle encoding of the *same* rotation: flip the axis
        # and use the complementary angle 2π - θ. Derived rather than hardcoded
        # so the assertion measures conversion error, not input mismatch.
        theta = np.linalg.norm(rotvec_a)
        rotvec_b = (-rotvec_a / theta * (2 * np.pi - theta)).astype(np.float32)

        rot6d_a = rotvec_to_rot6d(rotvec_a)
        rot6d_b = rotvec_to_rot6d(rotvec_b)

        # The two sign conventions encode the same physical rotation, so their
        # rot6d representations must be close (within floating-point error).
        np.testing.assert_allclose(rot6d_a, rot6d_b, atol=1e-5, rtol=1e-4)

    def test_state_rot6d_transform_converts_19d_to_22d(self):
        """UR5eStateRot6d expands the 3-channel rotvec to 6-channel rot6d."""
        pytest.importorskip("openpi", reason="OpenPi not installed in this venv")
        from rlinf.models.embodiment.openpi.dataconfig.ur5e_dataconfig import (
            UR5E_RAW_STATE_DIM,
            UR5E_ROT6D_STATE_DIM,
            UR5E_STATE_ROTVEC_SLICE,
            UR5eStateRot6d,
        )

        transform = UR5eStateRot6d()
        # Build a 19-D state: [gripper(1), tcp_force(6), xyz(3), rotvec(3), vel(6)]
        state_19d = np.zeros(UR5E_RAW_STATE_DIM, dtype=np.float32)
        state_19d[UR5E_STATE_ROTVEC_SLICE] = [1.976, -2.442, 0.008]

        data = {"observation/state": state_19d}
        result = transform(data)

        converted = result["observation/state"]
        assert converted.shape[-1] == UR5E_ROT6D_STATE_DIM, (
            f"Expected 22-D state after rot6d encoding, got {converted.shape}"
        )

        # The rotvec slice is replaced by a 6-D encoding.
        rot6d = converted[UR5E_STATE_ROTVEC_SLICE.start : UR5E_STATE_ROTVEC_SLICE.start + 6]
        assert rot6d.shape == (6,), f"rot6d slice has wrong shape: {rot6d.shape}"

    def test_state_rot6d_transform_is_idempotent(self):
        """Applying the transform twice does not double-convert."""
        pytest.importorskip("openpi", reason="OpenPi not installed in this venv")
        from rlinf.models.embodiment.openpi.dataconfig.ur5e_dataconfig import (
            UR5E_RAW_STATE_DIM,
            UR5E_STATE_ROTVEC_SLICE,
            UR5eStateRot6d,
        )

        transform = UR5eStateRot6d()
        state_19d = np.zeros(UR5E_RAW_STATE_DIM, dtype=np.float32)
        state_19d[UR5E_STATE_ROTVEC_SLICE] = [1.0, -2.0, 0.5]

        data = {"observation/state": state_19d}
        once = transform(data)
        twice = transform(once)

        np.testing.assert_array_equal(
            once["observation/state"],
            twice["observation/state"],
            err_msg="Transform is not idempotent",
        )


class TestGripperForwardFill:
    """Verify that forward_fill_gripper converts the dead zone to explicit commands."""

    def test_dead_zone_inherits_previous_command(self):
        """Values in (-threshold, +threshold) are replaced by the last effective cmd."""
        steps = [
            {"actions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])},  # open
            {"actions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])},  # dead zone → open
            {"actions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])},  # close
            {"actions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2])},  # dead zone → close
        ]
        cleaned = forward_fill_gripper(steps, threshold=0.5, initial_open=True)

        assert cleaned[0]["actions"][6] == 1.0, "First frame should be open"
        assert cleaned[1]["actions"][6] == 1.0, "Dead zone inherits open"
        assert cleaned[2]["actions"][6] == -1.0, "Third frame should be close"
        assert cleaned[3]["actions"][6] == -1.0, "Dead zone inherits close"

    def test_leading_dead_zone_uses_initial_state(self):
        """Frames before any effective command inherit the initial gripper state."""
        steps = [
            {"actions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])},
            {"actions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1])},
        ]
        # initial_open=False → the leading dead zone becomes -1.0 (closed)
        cleaned = forward_fill_gripper(steps, threshold=0.5, initial_open=False)

        assert cleaned[0]["actions"][6] == -1.0
        assert cleaned[1]["actions"][6] == -1.0


class TestTrimIdleBoundary:
    """Verify that trim_idle_boundary drops the bracketing zero-action frames."""

    def test_trims_leading_and_trailing_zeros(self):
        """Zero-action frames at the start and end are removed."""
        steps = [
            {"actions": np.zeros(7), "intervene_flag": np.array([False])},
            {"actions": np.zeros(7), "intervene_flag": np.array([False])},
            {"actions": np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), "intervene_flag": np.array([True])},
            {"actions": np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), "intervene_flag": np.array([True])},
            {"actions": np.zeros(7), "intervene_flag": np.array([False])},
        ]
        trimmed = trim_idle_boundary(steps, require_intervene=True)

        assert len(trimmed) == 2, f"Expected 2 frames after trimming, got {len(trimmed)}"
        # The two middle frames (with motion or intervene_flag) survive.
        assert np.any(trimmed[0]["actions"][:6] != 0.0)
        assert np.any(trimmed[1]["actions"][:6] != 0.0)

    def test_keeps_interior_zero_actions(self):
        """Zero actions inside the episode are preserved (operator holding still)."""
        steps = [
            {"actions": np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), "intervene_flag": np.array([True])},
            {"actions": np.zeros(7), "intervene_flag": np.array([True])},  # interior pause
            {"actions": np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), "intervene_flag": np.array([True])},
        ]
        trimmed = trim_idle_boundary(steps, require_intervene=True)

        assert len(trimmed) == 3, "Interior zero action should be kept"

    def test_returns_empty_when_all_idle(self):
        """An episode of all-zero actions is fully trimmed."""
        steps = [
            {"actions": np.zeros(7), "intervene_flag": np.array([False])},
            {"actions": np.zeros(7), "intervene_flag": np.array([False])},
        ]
        trimmed = trim_idle_boundary(steps, require_intervene=True)

        assert len(trimmed) == 0


class TestCleanUr5eEpisode:
    """Verify that clean_ur5e_episode applies both fixes and restores the done flag."""

    def test_combined_cleaning_and_done_flag(self):
        """trim → forward_fill → mark last frame done."""
        steps = [
            # Leading idle frames (will be trimmed)
            {"actions": np.zeros(7), "done": np.array([False]), "intervene_flag": np.array([False])},
            # Real demonstration starts
            {"actions": np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), "done": np.array([False]), "intervene_flag": np.array([True])},
            {"actions": np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), "done": np.array([False]), "intervene_flag": np.array([True])},  # gripper dead zone
            # Trailing idle frame (will be trimmed)
            {"actions": np.zeros(7), "done": np.array([True]), "intervene_flag": np.array([False])},
        ]

        cleaned = clean_ur5e_episode(steps, threshold=0.5, require_intervene=True)

        assert len(cleaned) == 2, f"Expected 2 frames after cleaning, got {len(cleaned)}"
        # Gripper channel is forward-filled: the dead zone inherits open (1.0).
        assert cleaned[1]["actions"][6] == 1.0, "Dead zone should inherit open"
        # Only the last surviving frame is marked done.
        assert not cleaned[0]["done"][0]
        assert cleaned[1]["done"][0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
