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

import numpy as np


@dataclass
class UR5eRobotState:
    """State representation for UR5e robot.

    Attributes:
        joint_positions: 6-DOF joint positions (rad).
        joint_velocities: 6-DOF joint velocities (rad/s).
        tcp_pose: End-effector pose [x, y, z, rx, ry, rz] (m, Euler XYZ rad).
        tcp_velocity: End-effector velocity [vx, vy, vz, wx, wy, wz] (m/s, rad/s).
        tcp_force: TCP force/torque [fx, fy, fz, mx, my, mz] (N, Nm).
        gripper_position: Gripper opening width (m), 0.0 = closed.
        gripper_state: Binary gripper state, 0 = closed, 1 = open.
    """

    joint_positions: np.ndarray = None
    joint_velocities: np.ndarray = None
    tcp_pose: np.ndarray = None
    tcp_velocity: np.ndarray = None
    tcp_force: np.ndarray = None
    gripper_position: float = 0.0
    gripper_state: int = 0

    def __post_init__(self):
        if self.joint_positions is None:
            self.joint_positions = np.zeros(6)
        if self.joint_velocities is None:
            self.joint_velocities = np.zeros(6)
        if self.tcp_pose is None:
            self.tcp_pose = np.zeros(6)
        if self.tcp_velocity is None:
            self.tcp_velocity = np.zeros(6)
        if self.tcp_force is None:
            self.tcp_force = np.zeros(6)
