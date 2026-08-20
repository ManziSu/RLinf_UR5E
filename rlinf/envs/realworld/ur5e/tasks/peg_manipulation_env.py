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

from dataclasses import dataclass

from ..ur5e_env import UR5eEnv, UR5eRobotConfig


@dataclass
class UR5ePegManipulationConfig(UR5eRobotConfig):
    """Task config for UR5e peg manipulation.

    Adds only task-specific defaults on top of :class:`UR5eRobotConfig`; every
    hardware/control field is inherited unchanged.
    """

    task_description: str = "ur5e peg manipulation"

    #: Whether to open the gripper on reset to release the peg before homing.
    release_peg_on_reset: bool = True


class UR5ePegManipulationEnv(UR5eEnv):
    """UR5e peg-manipulation task.

    Differs from the generic :class:`UR5eEnv` only in the reset behaviour: the
    peg must be released before the arm homes, otherwise a still-grasped peg is
    dragged out of the hole along the reset trajectory. All control, observation
    and reward logic is inherited.
    """

    CONFIG_CLS: type[UR5eRobotConfig] = UR5ePegManipulationConfig

    def go_to_rest(self, joint_reset: bool = False):
        # Release the peg before homing so it stays in the hole and does not
        # collide with the workspace during the reset motion.
        if getattr(self.config, "release_peg_on_reset", True):
            # set_gripper_command: 1 = open, 0 = close.
            self._controller.set_gripper_command(1.0).wait()
            self._prev_gripper_state = 1

        super().go_to_rest(joint_reset=joint_reset)
