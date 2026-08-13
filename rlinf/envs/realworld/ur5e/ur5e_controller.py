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

import threading
import time
from typing import Optional

import numpy as np

from rlinf.scheduler import Cluster, NodePlacementStrategy, Worker
from rlinf.utils.logging import get_logger

from .ur5e_robot_state import UR5eRobotState

# End-effector frame name in UR5e URDF.
_EEF_FRAME = "tool0"

# Control loop parameters.
_CONTROL_DT = 0.002  # 500 Hz (standard UR real-time control frequency)


class UR5eController(Worker):
    """UR5e robot arm controller.

    Wraps the UR real-time interface (RTDE) as a distributed
    :class:`Worker` so it can be placed on any node in the cluster.

    Communicates with the robot via TCP/IP using the RTDE protocol.
    Provides position control with optional velocity and acceleration scaling.

    All ``ur_rtde`` imports are deferred to :meth:`__init__` so this module
    can be imported on GPU-only nodes that do not have the UR driver installed.
    """

    @staticmethod
    def launch_controller(
        robot_ip: str,
        control_frequency: float = 500.0,
        env_idx: int = 0,
        node_rank: int = 0,
        worker_rank: int = 0,
        gripper_type: Optional[str] = None,
        gripper_port: Optional[str] = None,
        gripper_max_width: float = 0.085,
    ):
        """Launch a :class:`UR5eController` on the specified node.

        Args:
            gripper_type: ``"robotiq_2f85"``/``"robotiq_2f140"`` to drive a real
                Robotiq gripper over Modbus, or ``None`` to disable gripper I/O.
            gripper_port: Serial device for the gripper (e.g. ``/dev/ttyUSB0``).
            gripper_max_width: Fully-open width in metres (0.085 for the 2F-85).

        Returns:
            UR5eController: The launched remote controller instance.
        """
        cluster = Cluster()
        placement = NodePlacementStrategy(node_ranks=[node_rank])
        return UR5eController.create_group(
            robot_ip,
            control_frequency,
            gripper_type,
            gripper_port,
            gripper_max_width,
        ).launch(
            cluster=cluster,
            placement_strategy=placement,
            name=f"UR5eController-{worker_rank}-{env_idx}",
        )

    def __init__(
        self,
        robot_ip: str,
        control_frequency: float = 500.0,
        gripper_type: Optional[str] = None,
        gripper_port: Optional[str] = None,
        gripper_max_width: float = 0.085,
    ):
        super().__init__()
        self._logger = get_logger()

        # Lazy imports — keep this module importable on nodes without the driver.
        try:
            import rtde_control
            import rtde_receive
        except ImportError:
            raise ImportError(
                "ur_rtde package not found. Install with: pip install ur-rtde"
            )

        self._robot_ip = robot_ip
        self._control_frequency = control_frequency

        # Initialize RTDE connection.
        self._rtde_c = rtde_control.RTDEControlInterface(robot_ip)
        self._rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)

        if not self._rtde_c.isConnected() or not self._rtde_r.isConnected():
            raise RuntimeError(
                f"Failed to connect to UR5e at {robot_ip}. "
                "Check robot IP, network connection, and RTDE configuration."
            )

        self._logger.info(f"Connected to UR5e at {robot_ip}")

        # Get initial robot state.
        initial_q = np.array(self._rtde_r.getActualQ())

        # Control thread state.
        self._lock = threading.Lock()
        self._target_q = initial_q.copy()
        self._target_gripper = 0.0  # 0 = closed, 1 = open

        # Optional Robotiq gripper over Modbus/RS485. Deferred so the driver is
        # only required when a real gripper is configured.
        self._gripper = None
        self._gripper_max_width = gripper_max_width
        if gripper_type is not None and gripper_port is not None:
            self._init_gripper(gripper_type, gripper_port, gripper_max_width)

        self._control_running = True
        self._control_thread = threading.Thread(
            target=self._control_loop, daemon=True
        )
        self._control_thread.start()

    def _init_gripper(
        self, gripper_type: str, gripper_port: str, gripper_max_width: float
    ) -> None:
        """Connect and activate a Robotiq gripper; log and continue on failure."""
        if not gripper_type.startswith("robotiq"):
            self._logger.warning(
                f"Gripper type '{gripper_type}' has no driver wired in the UR5e "
                "controller; gripper commands will be no-ops."
            )
            return
        try:
            from rlinf.envs.realworld.common.gripper.robotiq_gripper import (
                RobotiqGripper,
            )

            self._gripper = RobotiqGripper(
                port=gripper_port, max_width=gripper_max_width
            )
            self._logger.info(f"UR5e Robotiq gripper ready on {gripper_port}")
        except Exception as exc:  # noqa: BLE001 - hardware init is best-effort
            self._gripper = None
            self._logger.error(
                f"Failed to initialize Robotiq gripper on {gripper_port}: {exc}. "
                "Gripper commands will be no-ops."
            )

    def _control_loop(self):
        """Background loop: send position commands at specified frequency."""
        dt = 1.0 / self._control_frequency
        next_time = time.monotonic()

        while self._control_running:
            with self._lock:
                target_q = self._target_q.copy()

            # Send servo command (asynchronous position control).
            self._rtde_c.servoJ(
                target_q.tolist(),
                velocity=0.5,  # Max joint velocity scaling
                acceleration=0.5,  # Max joint acceleration scaling
                dt=dt,
                lookahead_time=0.1,
                gain=300,
            )

            next_time += dt
            now = time.monotonic()
            sleep_duration = next_time - now
            if sleep_duration > 0:
                time.sleep(sleep_duration)
            else:
                next_time = now

    def is_robot_up(self) -> bool:
        """Return True when the robot is connected and operational."""
        try:
            return self._rtde_c.isConnected() and self._rtde_r.isConnected()
        except Exception:
            return False

    def get_state(self) -> UR5eRobotState:
        """Compute and return the current robot state.

        Returns:
            UR5eRobotState: Current joint positions, velocities, TCP pose, etc.
        """
        state = UR5eRobotState()

        # Read joint state.
        state.joint_positions = np.array(self._rtde_r.getActualQ())
        state.joint_velocities = np.array(self._rtde_r.getActualQd())

        # Read TCP pose (x, y, z, rx, ry, rz) in base frame.
        tcp_pose = np.array(self._rtde_r.getActualTCPPose())
        state.tcp_pose = tcp_pose

        # Read TCP velocity.
        tcp_speed = np.array(self._rtde_r.getActualTCPSpeed())
        state.tcp_velocity = tcp_speed

        # Gripper state. Report the normalized opening (0 = closed, 1 = open) so
        # proprio[0] tracks real hardware; fall back to the last command when no
        # gripper is connected.
        if self._gripper is not None:
            try:
                width = self._gripper.position  # metres, 0 = closed
                norm_open = float(
                    np.clip(width / max(self._gripper_max_width, 1e-6), 0.0, 1.0)
                )
                state.gripper_position = norm_open
                state.gripper_state = 1 if self._gripper.is_open else 0
            except Exception as exc:  # noqa: BLE001 - keep the control loop alive
                self._logger.warning(f"Gripper read failed: {exc}")
                state.gripper_position = float(self._target_gripper)
                state.gripper_state = 1 if self._target_gripper > 0.5 else 0
        else:
            state.gripper_position = float(self._target_gripper)
            state.gripper_state = 1 if self._target_gripper > 0.5 else 0

        return state

    def set_target_joint_positions(self, q: np.ndarray):
        """Set target joint positions for the controller.

        Args:
            q: Target joint positions (6,) in radians.
        """
        with self._lock:
            self._target_q = q.copy()

    def set_gripper_command(self, gripper_cmd: float):
        """Set gripper command (0 = close, 1 = open).

        Args:
            gripper_cmd: Gripper command in [0, 1].
        """
        with self._lock:
            self._target_gripper = gripper_cmd

        if self._gripper is None:
            return

        try:
            if gripper_cmd > 0.5:
                self._gripper.open()
            else:
                self._gripper.close()
        except Exception as exc:  # noqa: BLE001 - keep the control loop alive
            self._logger.warning(f"Gripper command failed: {exc}")

    def compute_ik(
        self, target_pose: np.ndarray, q_near: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """Solve inverse kinematics for a target TCP pose.

        Args:
            target_pose: Desired TCP pose ``[x, y, z, rx, ry, rz]`` (m, axis-angle
                rad) in the robot base frame — the same convention as
                ``getActualTCPPose``.
            q_near: Optional joint seed (6,) to bias the solution toward the
                current configuration and avoid discontinuous jumps. Defaults to
                the current measured joint positions.

        Returns:
            Joint positions (6,) as a numpy array, or ``None`` if no solution
            exists for the requested pose.
        """
        if q_near is None:
            q_near = np.array(self._rtde_r.getActualQ())
        pose_list = np.asarray(target_pose, dtype=np.float64).tolist()
        q_near_list = np.asarray(q_near, dtype=np.float64).tolist()

        # ur_rtde returns [] when the pose is unreachable.
        try:
            solution = self._rtde_c.getInverseKinematics(pose_list, q_near_list)
        except Exception as exc:  # noqa: BLE001
            self._logger.warning(f"IK call failed for pose {pose_list}: {exc}")
            return None
        if solution is None or len(solution) < 6:
            return None
        return np.array(solution[:6])

    def move_to_joint_positions(self, q: np.ndarray, velocity: float = 0.5, acceleration: float = 0.5):
        """Execute blocking move to target joint positions.

        Args:
            q: Target joint positions (6,) in radians.
            velocity: Joint velocity scaling [0, 1].
            acceleration: Joint acceleration scaling [0, 1].
        """
        self._rtde_c.moveJ(q.tolist(), velocity, acceleration)

    def stop(self):
        """Stop the controller and disconnect."""
        self._control_running = False
        if self._control_thread.is_alive():
            self._control_thread.join(timeout=1.0)

        self._rtde_c.servoStop()
        self._rtde_c.stopScript()
        self._rtde_c.disconnect()
        self._rtde_r.disconnect()

        self._logger.info("UR5e controller stopped")

    def __del__(self):
        """Cleanup on deletion."""
        if hasattr(self, "_control_running") and self._control_running:
            self.stop()
