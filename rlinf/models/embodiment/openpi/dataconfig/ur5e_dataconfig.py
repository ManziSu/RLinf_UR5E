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

"""UR5e dataconfig for OpenPi RLT.

Action space
------------
UR5e is controlled with 7-D end-effector commands
``[dx, dy, dz, drx, dry, drz, gripper]``, normalized to [-1, 1] by the
env (see ``UR5eRobotConfig.action_mode`` / ``pose_action_scale``).

**IMPORTANT:** The recorded actions are *not* metric pose increments. They are
persistent velocity-like commands consumed by a 500 Hz control loop that
accumulates them over multiple cycles (see ``UR5eController.set_target_tcp_delta``
and ``_update_tcp_control_target``). The achieved motion per step is ~3× larger
than the recorded command due to this integration. These actions are only valid
when replayed through the same controller stack; they are not portable to other
setups or mixable with metric delta datasets.

Because the actions are already in the env's own units, no Cartesian transforms
are needed here: no rotation_6d conversion (they are axis-angle *increments*,
not absolute orientations) and no delta_action computation (the actions are not
absolute poses to be differenced against the state).

State layout
------------
The state is a **19-D** vector built by ``RealWorldEnv._wrap_obs``, which
concatenates the ``UR5eRobotEnv._get_obs`` state keys in *alphabetical* order:

======  ==================  =================================================
index   field               notes
======  ==================  =================================================
0       gripper_position    normalized opening, 0 = closed, 1 = open
1:7     tcp_force           ``[Fx, Fy, Fz, Tx, Ty, Tz]``
7:10    tcp_pose xyz        metres, base frame
10:13   tcp_pose rotvec     axis-angle radians, base frame
13:19   tcp_velocity        ``[vx, vy, vz, wx, wy, wz]``
======  ==================  =================================================

The axis-angle orientation is *not* fed to the model as-is.  ``rotvec`` and
``-rotvec`` (scaled to ``2*pi - theta``) denote the same physical rotation, and
UR5e wrist poses in this workcell sit at ``|rotvec| ~ pi`` — exactly where the
solver flips sign between consecutive samples.  Raw, those flips look like a
2*pi orientation jump, which corrupts the normalization statistics and shows the
policy a discontinuity that never physically happened.  :class:`UR5eStateRot6d`
re-encodes the three rotvec channels as a 6-D rotation, which is a function of
the rotation matrix and therefore identical for both sign conventions, widening
the state to 22-D.

:class:`UR5eStateSelect` then drops eight noise-only channels — the six
``tcp_force`` readings and the two locked-axis angular velocities ``wx``/``wy``.
Under ``discrete_state_input=True`` the state is bucketed into 256 bins and
spliced into the text prompt, so a channel that drifts across bins without
carrying signal rewrites prompt tokens every frame.  See that class for the
per-channel measurements.  The state handed to the model is **14-D**:

``[gripper(1), xyz(3), rot6d(6), vx, vy, vz, wz]``

Pipeline
--------
This module provides a DataConfigFactory that:
  1. Repacks LeRobot dataset fields (image/state/actions/prompt) into the
     format expected by the OpenPi model.
  2. Canonicalizes the state orientation to rot6d (19-D → 22-D).
  3. Drops the noise-only state channels (22-D → 14-D).
  4. Zero-pads actions to the model's action dimension.
  5. Injects a default_prompt if the dataset lacks task descriptions.

Steps 2 and 3 sit in ``data_transforms.inputs``, which both the training
dataloader and ``create_trained_policy`` execute, so the layout the norm stats
were computed over is exactly the layout served at inference.

Both are idempotent, which is what lets the chain accept either entry width:

* **Live env** (``RealWorldEnv._wrap_obs``) hands over the raw 19-D state, and
  steps 2 and 3 run for real: 19 → 22 → 14.
* **Collected dataset** frames are already 14-D, because
  ``CollectEpisodeWrapper._transform_state_for_storage`` runs this same pair of
  transforms before writing them. Both steps pass 14-D through, so the chain is
  a no-op and offline training reads exactly what the collector stored.

The state reaching the model is 14-D on either path.

Not handled here
----------------
Two defects in raw teleop recordings need whole-episode context and so cannot
be fixed by these per-sample transforms — the stateful gripper dead zone and
the idle frames bracketing each episode.  Run
``rlinf.data.postprocess.ur5e_episode_clean`` over the dataset first; see that
module for details.

Datasets collected before the switch to ``action_mode: delta_pose`` hold
absolute joint targets in the same 7-D slot and are numerically
indistinguishable here, so they must not be mixed with delta-pose datasets.
Likewise, datasets recorded when the env still reported joint positions carry a
25-D state and will be rejected by the dimension check below.
"""

import dataclasses
import pathlib

import numpy as np
import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory
from typing_extensions import override

from rlinf.utils.rot6d import rotvec_to_rot6d

#: Width of the state vector emitted by ``RealWorldEnv._wrap_obs`` for UR5e.
UR5E_RAW_STATE_DIM = 19

#: Slice of the raw state holding the TCP orientation as an axis-angle vector.
UR5E_STATE_ROTVEC_SLICE = slice(10, 13)

#: Width after :class:`UR5eStateRot6d` expands rotvec (3) into rot6d (6).
UR5E_ROT6D_STATE_DIM = UR5E_RAW_STATE_DIM + 3

#: Channels dropped by :class:`UR5eStateSelect`, as indices into the 22-D
#: rot6d-encoded state. ``tcp_force`` (1:7) is pure sensor noise at 10 fps
#: (lag-1 autocorrelation 0.47-0.59), and ``wx``/``wy`` (19, 20) are the
#: locked-axis angular velocities (lag-1 0.30 and -0.04, i.e. white noise).
#: See :class:`UR5eStateSelect` for the full rationale.
UR5E_DROPPED_STATE_INDICES = (1, 2, 3, 4, 5, 6, 19, 20)

#: Width after :class:`UR5eStateSelect` drops the noise-only channels.
UR5E_SELECTED_STATE_DIM = UR5E_ROT6D_STATE_DIM - len(UR5E_DROPPED_STATE_INDICES)


@dataclasses.dataclass(frozen=True)
class UR5eJointDataConfig(DataConfigFactory):
    """DataConfig factory for UR5e control (7-D normalized EE-delta actions).

    The class name is kept for backward compatibility with existing configs
    that reference ``UR5eJointDataConfig`` by name; the transforms are
    pass-through and so are agnostic to the action semantics.

    Args:
        default_prompt: Injected into examples that lack a "prompt" key (e.g.
            "insert the peg in the hole"). LeRobot datasets from
            KeyboardStartEndWrapper do not record task descriptions, so this
            provides a fallback for the language-conditioned VLA.
        output_action_dim: Number of unpaddled actions to return from the
            output transform (default 7 for UR5e). The model may pad actions
            to a wider dimension internally; this slices back to the env's
            actual action space.
        dropped_state_indices: Channels of the 22-D rot6d state to discard as
            noise-only, as indices into that 22-D vector. Defaults to the
            force/torque block plus the locked-axis angular velocities; see
            :class:`UR5eStateSelect`. Pass ``()`` to keep all 22 channels,
            which requires regenerating norm stats.
    """

    default_prompt: str | None = "insert the peg in the hole"
    output_action_dim: int = 7
    pad_state: bool = False  # UR5e state is narrower than 32; no padding for pi0.5
    dropped_state_indices: tuple[int, ...] = UR5E_DROPPED_STATE_INDICES

    @staticmethod
    def generate_observations(
        image: np.ndarray, state: np.ndarray, prompt: str
    ) -> dict:
        """Creates an input example for the UR5e policy.

        Args:
            image: RGB image from primary camera, shape [H, W, 3].
            state: 19-D UR5e state vector (gripper_position, tcp_force,
                tcp_pose, tcp_velocity), sorted alphabetically by
                RealWorldEnv._wrap_obs. Widened to 22-D by rot6d encoding, then
                narrowed to 14-D by dropping the noise-only channels.
            prompt: Task description string.

        Returns:
            Dict with keys "observation/image", "observation/state", "prompt".
        """
        return {
            "observation/image": image,
            "observation/state": state,
            "prompt": prompt,
        }

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        """Build the DataConfig with UR5e-specific transforms.

        The pipeline is minimal because the env already emits normalized
        EE-delta actions:
          1. RepackTransform: rename LeRobot keys to OpenPi's convention.
          2. UR5eJointInputs/Outputs: pass-through transforms (no rotation
             conversion, no delta computation).
          3. ModelTransformFactory: standard prompt injection + normalization.

        Args:
            assets_dirs: Directory containing norm_stats.json and other assets.
            model_config: OpenPi model config (provides action_dim, model_type).

        Returns:
            DataConfig instance ready for use in the OpenPi training loop.
        """
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/extra_view_image-0": "extra_view_image-0",
                        "observation/extra_view_image-1": "extra_view_image-1",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # Apply rot6d conversion to fix the rotvec sign ambiguity at |rotvec| ~ pi,
        # then validate dimensions. Actions are already normalized EE increments
        # and pass through unchanged. Both state transforms are idempotent, so
        # the chain is a no-op on datasets that already store the selected width
        # (CollectEpisodeWrapper applies the same pair before writing frames).
        selected_state_dim = UR5E_ROT6D_STATE_DIM - len(self.dropped_state_indices)
        data_transforms = _transforms.Group(
            inputs=[
                UR5eStateRot6d(selected_state_dim=selected_state_dim),
                UR5eStateSelect(drop_indices=self.dropped_state_indices),
                UR5eJointInputs(
                    action_dim=model_config.action_dim,
                    model_type=model_config.model_type,
                    expected_state_dim=selected_state_dim,
                    pad_state=self.pad_state,
                ),
            ],
            outputs=[UR5eJointOutputs(output_action_dim=self.output_action_dim)],
        )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(
            model_config
        )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


# ============================================================================
# Transforms for UR5e EE-delta actions.
#
# Actions pass through (they are already normalized increments). The state
# orientation is re-encoded to rot6d so the axis-angle sign ambiguity at
# |rotvec| ~ pi does not reach the model.
# ============================================================================


class UR5eStateRot6d(_transforms.DataTransformFn):
    """Re-encode the state's axis-angle TCP orientation as a 6-D rotation.

    ``UR5eRobotEnv`` reports orientation as the axis-angle vector RTDE returns,
    and RTDE is free to flip between ``rotvec`` and the equivalent
    opposite-axis representation for the same physical pose. At the
    ``|rotvec| ~ pi`` wrist poses this workcell uses, that flip happens
    frequently between consecutive frames and looks like a ~2*pi orientation
    jump in the raw data.

    Both sign conventions decode to the same rotation matrix, so encoding the
    matrix's first two columns (rot6d) removes the ambiguity. The rewritten
    state keeps every other channel in place:

    ``[gripper(1), tcp_force(6), xyz(3), rot6d(6), tcp_velocity(6)]`` = 22-D.

    Applied to ``observation/state`` before any normalization, so norm stats are
    computed over the continuous encoding. :class:`UR5eStateSelect` runs next
    and narrows this to the 14 channels the model actually sees.

    Datasets recorded by ``CollectEpisodeWrapper`` already store the fully
    transformed 14-D state (the collector runs this same pair of transforms
    before writing frames), so that width is passed through untouched and the
    whole chain becomes a no-op. Without it, the offline path would fail on its
    own recordings: :class:`UR5eStateSelect` accepts 14-D but runs *second*, so
    this transform would reject the state before it got there.
    """

    def __init__(
        self,
        rotvec_slice: slice = UR5E_STATE_ROTVEC_SLICE,
        raw_state_dim: int = UR5E_RAW_STATE_DIM,
        selected_state_dim: int = UR5E_SELECTED_STATE_DIM,
    ):
        self.rotvec_slice = rotvec_slice
        self.raw_state_dim = raw_state_dim
        self.selected_state_dim = selected_state_dim

    def __call__(self, data: dict) -> dict:
        """Replace the rotvec channels of ``observation/state`` with rot6d.

        Args:
            data: Dict carrying ``"observation/state"``, shape ``(..., 19)`` for
                a live env observation or ``(..., 14)`` for a frame read back
                from a collected dataset.

        Returns:
            The same dict with ``"observation/state"`` widened to
            ``(..., 22)``. States that are already rot6d-encoded (22-D) or
            already channel-selected (14-D) are passed through, so the
            transform is idempotent and safe to re-run over stored data.

        Raises:
            ValueError: If the state width is none of the raw, converted, or
                selected dimensions — most likely a dataset recorded under a
                different observation layout (e.g. the older 25-D joint-state
                format), which must not be silently reinterpreted.
        """
        if "observation/state" not in data:
            return data

        state = np.asarray(data["observation/state"])
        width = state.shape[-1]
        if width == UR5E_ROT6D_STATE_DIM:
            return data
        # Already narrowed by UR5eStateSelect: the rotvec channels this
        # transform rewrites no longer exist, so there is nothing to do. Guarded
        # against a drop_indices choice that makes the selected width collide
        # with the raw width, where converting is the correct reading.
        if width == self.selected_state_dim and width != self.raw_state_dim:
            return data
        if width != self.raw_state_dim:
            raise ValueError(
                f"UR5e state must be {self.raw_state_dim}-D (raw), "
                f"{UR5E_ROT6D_STATE_DIM}-D (rot6d-encoded), or "
                f"{self.selected_state_dim}-D (channel-selected), got "
                f"{state.shape}. A 25-D state comes from the superseded "
                "joint-observation layout and is not compatible with this config."
            )

        rotvec = state[..., self.rotvec_slice]
        rot6d = rotvec_to_rot6d(rotvec).astype(state.dtype)
        converted = np.concatenate(
            [
                state[..., : self.rotvec_slice.start],
                rot6d,
                state[..., self.rotvec_slice.stop :],
            ],
            axis=-1,
        )
        data["observation/state"] = converted
        return data


class UR5eStateSelect(_transforms.DataTransformFn):
    """Drop the state channels that carry only sensor noise.

    ``pi05_ur5e_state`` sets ``discrete_state_input=True``, so the normalized
    state is bucketed into 256 bins and spliced into the *text* prompt (see
    openpi's ``PaligemmaTokenizer.tokenize``). Every bin change rewrites a
    prompt token, so a channel with no signal but wide bin drift injects a
    random string into the prompt on every frame.

    Measured on the 20260820 SpaceMouse recordings, per-frame bin churn out of
    256, alongside lag-1 autocorrelation as the signal/noise discriminator:

    ==========  ==========  =========  ==================================
    channel     bin churn   lag-1 ac   verdict
    ==========  ==========  =========  ==================================
    ``wy``            50.6     -0.04   white noise -- dropped
    ``wx``            40.0      0.30   white noise -- dropped
    ``Fx``            28.5      0.47   noise-dominated -- dropped
    ``Fz``            24.1      0.54   noise-dominated -- dropped
    ``Fy``            23.2      0.47   noise-dominated -- dropped
    ``Tz``            19.9      0.85   noise-dominated -- dropped
    ``Ty``            14.5      0.57   noise-dominated -- dropped
    ``Tx``            11.0      0.59   noise-dominated -- dropped
    ``r6_5``          10.9      0.96   kept: compliance drift under load
    ``wz``             7.8      0.90   kept: tracks commanded yaw
    ``r6_2``           6.6      0.99   kept: compliance drift under load
    ==========  ==========  =========  ==================================

    ``wx``/``wy`` are noise because ``spacemouse.rotation_axes: z`` locks roll
    and pitch, leaving only RTDE's numerical-differentiation error. ``wz`` is
    kept despite looking noisy by bin count: ``corr(drz[t], wz[t+1]) = -0.996``.

    The force/torque group is real physics but unusable as a single-frame
    reading at 10 fps -- the policy sees a random phase of the contact
    vibration. Smoothing was considered and rejected: a causal EMA cannot be
    reproduced inside a per-sample openpi transform (the training dataloader
    samples frames out of order), and filtering only on the collection side
    would create a train/serve mismatch that surfaces only on the real robot.

    Result: 22-D → 14-D, and total per-frame bin churn drops from 295 to 76.

    Applied *after* :class:`UR5eStateRot6d` and before normalization, so norm
    stats are computed over exactly the channels the model sees. Because this
    lives in ``data_transforms.inputs``, both training
    (``data_loader.transform_dataset``) and inference
    (``policy_config.create_trained_policy``) run it -- there is no path that
    normalizes one layout and serves another.

    Re-enable the force channels by passing ``drop_indices=()`` if a later
    stage needs force feedback; the norm stats and any checkpoint trained
    against the 14-D layout would then have to be regenerated.
    """

    def __init__(
        self,
        drop_indices: tuple[int, ...] = UR5E_DROPPED_STATE_INDICES,
        input_state_dim: int = UR5E_ROT6D_STATE_DIM,
    ):
        self.drop_indices = tuple(drop_indices)
        self.input_state_dim = input_state_dim
        self.keep_indices = [
            i for i in range(input_state_dim) if i not in set(self.drop_indices)
        ]

    def __call__(self, data: dict) -> dict:
        """Select the retained channels of ``observation/state``.

        Args:
            data: Dict carrying ``"observation/state"`` of width
                ``input_state_dim`` (rot6d-encoded). Passed through untouched if
                the key is absent.

        Returns:
            The same dict with ``"observation/state"`` narrowed to
            ``len(self.keep_indices)`` channels. Already-narrowed states are
            passed through, so the transform is idempotent.

        Raises:
            ValueError: If the state width is neither the expected input width
                nor the already-selected width. Silently reinterpreting an
                unexpected layout would drop the wrong physical channels.
        """
        if "observation/state" not in data:
            return data

        state = np.asarray(data["observation/state"])
        width = state.shape[-1]
        if width == len(self.keep_indices):
            return data
        if width != self.input_state_dim:
            raise ValueError(
                f"UR5e state must be {self.input_state_dim}-D (rot6d-encoded) "
                f"or {len(self.keep_indices)}-D (already selected), got "
                f"{state.shape}."
            )

        data["observation/state"] = state[..., self.keep_indices]
        return data


def _parse_image(image) -> np.ndarray:
    """Convert image to uint8 HWC format (LeRobot stores float32 CHW)."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        import einops

        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _extract_extra_views(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (extra_view_0, extra_view_1) from stacked or split keys."""
    stacked = data.get("observation/extra_view_image")
    if stacked is not None:
        extra = np.asarray(stacked)
        return _parse_image(extra[0]), _parse_image(extra[1])
    return (
        _parse_image(data["observation/extra_view_image-0"]),
        _parse_image(data["observation/extra_view_image-1"]),
    )


class UR5eJointInputs(_transforms.DataTransformFn):
    """Build pi0/pi05 input dict from UR5e observations.

    UR5e actions are already normalized 7-D EE increments
    ``[dx, dy, dz, drx, dry, drz, gripper]``, so no rotation conversion or
    delta computation is needed on them — only zero-padding out to the model's
    action dimension. The state is expected to have already passed through
    :class:`UR5eStateRot6d` and :class:`UR5eStateSelect`.

    The three Basler cameras are mapped to pi0's standard slots:
      - ``observation/image`` → ``base_0_rgb`` (third-person)
      - ``observation/extra_view_image-0`` → ``left_wrist_0_rgb``
      - ``observation/extra_view_image-1`` → ``right_wrist_0_rgb``
    """

    def __init__(
        self,
        action_dim: int,
        model_type: _model.ModelType,
        expected_state_dim: int = UR5E_SELECTED_STATE_DIM,
        pad_state: bool = False,
    ):
        self.action_dim = action_dim
        self.model_type = model_type
        self.expected_state_dim = expected_state_dim
        self.pad_state = pad_state

    def __call__(self, data: dict) -> dict:
        """Convert UR5e observation dict to pi0/pi05 input format.

        Args:
            data: Dict with keys ``"observation/state"`` (14-D: rot6d-encoded
                and channel-selected), ``"observation/image"`` (primary),
                ``"observation/extra_view_image-0/1"`` (auxiliary), and
                optionally ``"actions"``, ``"prompt"``.

        Returns:
            Dict with keys ``"state"``, ``"image"`` (nested dict of three views),
            ``"image_mask"``, and optionally ``"actions"`` (zero-padded to
            ``action_dim``) and ``"prompt"``.

        Raises:
            ValueError: If ``"actions"`` is wider than the model's action
                dimension, which would silently truncate real commands.
        """
        state = data["observation/state"]
        assert state.shape[-1] == self.expected_state_dim, (
            f"UR5e state must be {self.expected_state_dim}-D after rot6d "
            f"encoding and channel selection, got {state.shape}"
        )

        if self.pad_state:
            state = _transforms.pad_to_dim(state, self.action_dim)

        base_image = _parse_image(data["observation/image"])
        extra_0, extra_1 = _extract_extra_views(data)

        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": extra_0,
                "right_wrist_0_rgb": extra_1,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        # Actions are only present during training. The dataset stores the env's
        # native 7-D command, which is narrower than the model's action head, so
        # zero-pad it out to ``action_dim`` the same way ``FrankaEEInputs`` does.
        # ``UR5eJointOutputs`` slices the padding back off at inference.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            if actions.shape[-1] > self.action_dim:
                raise ValueError(
                    f"UR5e actions must be at most {self.action_dim}-D (the "
                    f"model action dimension), got {actions.shape}."
                )
            inputs["actions"] = _transforms.pad_to_dim(actions, self.action_dim)

        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt

        return inputs


class UR5eJointOutputs(_transforms.DataTransformFn):
    """Output transform for UR5e EE-delta actions.

    The model predicts normalized TCP increments in the env's own units, which
    is exactly what ``UR5eRobotEnv.step`` consumes, so nothing is undone here.
    The rot6d state encoding is input-only and has no action-side inverse.

    If the model action dimension was padded (e.g., to fit a wider action head),
    this transform slices back to the first ``output_action_dim`` dimensions.
    """

    def __init__(self, output_action_dim: int = 7):
        self.output_action_dim = output_action_dim

    def __call__(self, data: dict) -> dict:
        """Trim actions to the actual UR5e action dimension.

        Args:
            data: Dict with "actions" (shape [T, A] or [B, T, A], A >= 7).

        Returns:
            Dict with "actions" sliced to [..., :output_action_dim].
        """
        if "actions" in data:
            data["actions"] = np.asarray(data["actions"])[..., : self.output_action_dim]
        return data
