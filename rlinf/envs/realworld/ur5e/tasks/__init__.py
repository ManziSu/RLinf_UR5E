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

from __future__ import annotations

from typing import Any, Mapping

import gymnasium as gym
from gymnasium.envs.registration import register

from rlinf.envs.realworld.common.wrappers import apply_ur5e_wrappers
from rlinf.envs.realworld.ur5e.tasks.peg_manipulation_env import (
    UR5ePegManipulationConfig as UR5ePegManipulationConfig,
)
from rlinf.envs.realworld.ur5e.tasks.peg_manipulation_env import (
    UR5ePegManipulationEnv as UR5ePegManipulationEnv,
)


def create_ur5e_peg_manipulation_env(
    override_cfg: dict[str, Any],
    worker_info: Any,
    hardware_info: Any,
    env_idx: int,
    env_cfg: Mapping[str, Any],
) -> gym.Env:
    """Factory for the UR5e peg-manipulation task.

    The robot/task parameters come from ``override_cfg`` (the ``override_cfg``
    block in the env YAML), which :class:`UR5ePegManipulationEnv` turns into a
    :class:`UR5ePegManipulationConfig`.

    UR5e takes end-effector pose increments, and :func:`apply_ur5e_wrappers`
    applies only the teleop-intervention and keyboard wrappers -- the
    Cartesian-pose wrappers used by the Franka single-arm stack
    (``RelativeFrame`` / ``Quat2EulerWrapper``) are intentionally NOT applied,
    since they assume a quaternion TCP pose. The teleop wrapper supplies
    ``intervene_action`` and the ``rlt_policy_switch`` keyboard wrapper supplies
    ``rlt_switch_flags``, both required by RLT's realworld route.
    """
    env = UR5ePegManipulationEnv(
        override_cfg=override_cfg,
        worker_info=worker_info,
        hardware_info=hardware_info,
        env_idx=env_idx,
    )
    return apply_ur5e_wrappers(env, env_cfg)


register(
    id="UR5ePegManipulationEnv-v1",
    entry_point="rlinf.envs.realworld.ur5e.tasks:create_ur5e_peg_manipulation_env",
)

__all__ = [
    "UR5ePegManipulationConfig",
    "UR5ePegManipulationEnv",
    "create_ur5e_peg_manipulation_env",
]
