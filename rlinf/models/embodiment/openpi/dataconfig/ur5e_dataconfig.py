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

UR5e is controlled with 7-D end-effector pose increments
``[dx, dy, dz, drx, dry, drz, gripper]``, already normalized to [-1, 1] by the
env (see ``UR5eRobotConfig.action_mode`` / ``pose_action_scale``). Because the
recorded actions are *already* deltas in the env's own units, no Cartesian pose
transforms are needed here: no rotation_6d conversion (the env uses axis-angle
increments, not absolute orientations) and no delta_action computation (the
actions are not absolute poses to be differenced against the state).

The state is a 25-D vector from RealWorldEnv._wrap_obs (sorted concat of
gripper_position, joint_positions, joint_velocities, tcp_pose, tcp_velocity).

This module provides a DataConfigFactory that:
  1. Repacks LeRobot dataset fields (image/state/actions/prompt) into the
     format expected by the OpenPi model.
  2. Applies minimal pass-through transforms.
  3. Injects a default_prompt if the dataset lacks task descriptions.

Datasets collected before the switch to ``action_mode: delta_pose`` hold
absolute joint targets in the same 7-D slot and are numerically
indistinguishable here, so they must not be mixed with delta-pose datasets.
"""

import dataclasses
import pathlib

import numpy as np
import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory
from typing_extensions import override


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
    """

    default_prompt: str | None = "insert the peg in the hole"

    @staticmethod
    def generate_observations(
        image: np.ndarray, state: np.ndarray, prompt: str
    ) -> dict:
        """Creates an input example for the UR5e policy.

        Args:
            image: RGB image from wrist_0 camera, shape [H, W, 3].
            state: 25-D UR5e state vector (gripper_position, joint_positions,
                joint_velocities, tcp_pose, tcp_velocity), sorted alphabetically
                by RealWorldEnv._wrap_obs.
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
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # Minimal pass-through (no rotation/delta): actions are already
        # normalized EE increments. UR5eJointInputs/Outputs are identity.
        data_transforms = _transforms.Group(
            inputs=[
                UR5eJointInputs(
                    action_dim=model_config.action_dim,
                    model_type=model_config.model_type,
                )
            ],
            outputs=[UR5eJointOutputs()],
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
# Minimal pass-through transforms for UR5e EE-delta actions.
# ============================================================================


class UR5eJointInputs(_transforms.DataTransform):
    """Input transform for UR5e actions (identity on state/actions).

    UR5e actions are already normalized 7-D EE increments
    ``[dx, dy, dz, drx, dry, drz, gripper]``, so no rotation conversion or
    delta computation is needed. This transform is a structural placeholder
    matching the FrankaEEInputs API.
    """

    def __init__(self, action_dim: int, model_type: str):
        self.action_dim = action_dim
        self.model_type = model_type

    def __call__(self, data: dict) -> dict:
        """Pass through state and actions unchanged (already in model format).

        Args:
            data: Dict with keys "observation/state" (25-D UR5e state) and
                "actions" (7-D EE delta + gripper).

        Returns:
            Same dict, unchanged. The actions are already normalized deltas.
        """
        # Sanity check: UR5e state is 25-D, actions are 7-D.
        state = data["observation/state"]
        actions = data["actions"]
        assert state.shape[-1] == 25, f"UR5e state must be 25-D, got {state.shape}"
        assert (
            actions.shape[-1] == self.action_dim
        ), f"UR5e actions must be {self.action_dim}-D, got {actions.shape}"
        return data


class UR5eJointOutputs(_transforms.DataTransform):
    """Output transform for UR5e EE-delta actions (identity)."""

    def __call__(self, data: dict) -> dict:
        """Pass through actions unchanged (already normalized EE increments).

        Args:
            data: Dict with "actions" (7-D EE delta + gripper).

        Returns:
            Same dict, unchanged.
        """
        return data
