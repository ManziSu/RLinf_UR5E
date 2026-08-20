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
from scipy.spatial.transform import Rotation as Rot

from rlinf.envs.realworld.common.pose_utils import (
    DEFAULT_ROTATION_FRAME,
    compose_rotation,
    validate_rotation_frame,
)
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
        delta_smooth_alpha: float = 0.15,
        max_tcp_delta_per_step_m: float = 0.02,
        max_tcp_delta_per_step_rad: float = 0.1,
        ee_pose_limit_min: Optional[list] = None,
        ee_pose_limit_max: Optional[list] = None,
        rotation_frame: str = DEFAULT_ROTATION_FRAME,
    ):
        """Launch a :class:`UR5eController` on the specified node.

        Args:
            gripper_type: ``"robotiq_2f85"``/``"robotiq_2f140"`` to drive a real
                Robotiq gripper over Modbus, or ``None`` to disable gripper I/O.
            gripper_port: Serial device for the gripper (e.g. ``/dev/ttyUSB0``).
            gripper_max_width: Fully-open width in metres (0.085 for the 2F-85).
            delta_smooth_alpha: Smoothing factor for incremental control (0-1).
            max_tcp_delta_per_step_m: Max position delta per control step (meters).
            max_tcp_delta_per_step_rad: Max orientation delta per control step (radians).
            ee_pose_limit_min: Lower TCP-position safety box ``[x, y, z]`` (m,
                base frame), enforced on every servo target. ``None`` disables it.
            ee_pose_limit_max: Upper TCP-position safety box ``[x, y, z]`` (m).
            rotation_frame: ``"tool"`` or ``"base"`` — the frame TCP rotation
                increments are expressed in. See ``common/pose_utils.py``.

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
            delta_smooth_alpha,
            max_tcp_delta_per_step_m,
            max_tcp_delta_per_step_rad,
            ee_pose_limit_min,
            ee_pose_limit_max,
            rotation_frame,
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
        delta_smooth_alpha: float = 0.15,
        max_tcp_delta_per_step_m: float = 0.02,
        max_tcp_delta_per_step_rad: float = 0.1,
        ee_pose_limit_min: Optional[list] = None,
        ee_pose_limit_max: Optional[list] = None,
        rotation_frame: str = DEFAULT_ROTATION_FRAME,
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

        # ``isConnected`` only reports the socket state. Without the URScript
        # control program running on the controller every servo command is
        # silently dropped, which looks like a dead arm with no error anywhere.
        if not self._rtde_c.isProgramRunning():
            raise RuntimeError(
                f"Connected to UR5e at {robot_ip} but the RTDE control script is "
                "not running, so motion commands would be silently ignored. "
                "Check that the teach pendant is in Remote Control mode, the arm "
                "is powered on with brakes released, no program is running on the "
                "pendant, and no other process holds the RTDE connection."
            )

        self._logger.info(f"Connected to UR5e at {robot_ip}")

        # Get initial robot state.
        initial_q = np.array(self._rtde_r.getActualQ())

        # Control thread state. ``_lock`` guards only the small target values so
        # the control thread never blocks on a slow RTDE round trip.
        self._lock = threading.Lock()
        self._target_q = initial_q.copy()
        self._target_pose = np.array(self._rtde_r.getActualTCPPose())  # [x, y, z, rx, ry, rz]

        # Incremental control mode: store delta instead of absolute target
        self._target_delta = np.zeros(6, dtype=np.float64)  # TCP pose delta per step
        self._smoothed_delta = np.zeros(6, dtype=np.float64)  # Smoothed delta for gradual changes
        self._desired_pose = self._target_pose.copy()  # Fallback for absolute mode
        self._target_gripper = 0.0  # 0 = closed, 1 = open
        self._use_servo_l = True  # Use servoL (Cartesian) instead of servoJ (joint)
        self._incremental_mode = True  # Use delta-based control (safer)

        # Smooth motion parameters
        self._smooth_alpha = 0.3  # Interpolation factor for absolute mode
        self._delta_smooth_alpha = delta_smooth_alpha  # Smoothing for incremental delta changes

        # Safety limits for incremental control
        self._max_pos_delta_per_step = max_tcp_delta_per_step_m
        self._max_rot_delta_per_step = max_tcp_delta_per_step_rad

        # TCP-position safety box, enforced on every servo target regardless of
        # control mode. The env-side clamp in ``_integrate_delta_pose`` only
        # covers the absolute-target path, so without this the box silently does
        # nothing in the (default) incremental mode.
        if (ee_pose_limit_min is None) != (ee_pose_limit_max is None):
            raise ValueError(
                "ee_pose_limit_min and ee_pose_limit_max must both be set or "
                "both be None."
            )
        if ee_pose_limit_min is None:
            self._ee_pose_limit_min = None
            self._ee_pose_limit_max = None
            self._logger.warning(
                "No TCP position safety box configured (ee_pose_limit_min/max "
                "are None); servo targets will not be bounded."
            )
        else:
            self._ee_pose_limit_min = np.asarray(ee_pose_limit_min, dtype=np.float64)
            self._ee_pose_limit_max = np.asarray(ee_pose_limit_max, dtype=np.float64)

        # Frame the rotation increment is expressed in. Shared with the env and
        # the teleop wrapper so all three agree; see ``common/pose_utils.py``.
        self._rotation_frame = validate_rotation_frame(rotation_frame)

        # ``RTDEControlInterface``/``RTDEReceiveInterface`` are not thread safe:
        # concurrent calls interleave request/response frames on one socket. The
        # control thread and the env-facing methods (get_state, compute_ik,
        # move_to_joint_positions, stop) both reach the driver, so serialize
        # every driver call on a dedicated lock.
        self._rtde_lock = threading.Lock()

        # Set while a blocking motion (moveJ) owns the robot, so the servo loop
        # pauses instead of fighting it for control.
        self._blocking_motion = False

        # Optional Robotiq gripper over Modbus/RS485. Deferred so the driver is
        # only required when a real gripper is configured.
        self._gripper = None
        self._gripper_max_width = gripper_max_width
        if gripper_type is not None:
            self._init_gripper(gripper_type, gripper_port, gripper_max_width)

        self._control_running = True
        self._control_thread = threading.Thread(
            target=self._control_loop, daemon=True
        )
        self._control_thread.start()

    def _init_gripper(
        self, gripper_type: str, gripper_port: Optional[str], gripper_max_width: float
    ) -> None:
        """Connect and activate a Robotiq gripper; log and continue on failure.

        ``gripper_port=None`` selects the URCap socket path (port 63352 on the UR
        controller); a device path selects the direct serial/Modbus driver.
        """
        if not gripper_type.startswith("robotiq"):
            self._logger.warning(
                f"Gripper type '{gripper_type}' has no driver wired in the UR5e "
                "controller; gripper commands will be no-ops."
            )
            return

        # If gripper_port is None, use URCap socket connection (port 63352)
        # Otherwise use direct serial/Modbus connection
        if gripper_port is None:
            try:
                from rlinf.envs.realworld.common.gripper.robotiq_gripper_socket import (
                    RobotiqGripperSocket,
                )

                self._logger.info(f"Initializing Robotiq gripper via URCap socket at {self._robot_ip}:63352...")
                self._gripper = RobotiqGripperSocket(
                    robot_ip=self._robot_ip,
                    port=63352,  # Robotiq URCap socket port
                    max_width=gripper_max_width
                )
                self._logger.info(f"UR5e Robotiq gripper ready via URCap socket (port 63352)")
            except Exception as exc:  # noqa: BLE001 - hardware init is best-effort
                self._gripper = None
                self._logger.error(
                    f"Failed to initialize Robotiq gripper via URCap socket: {exc}. "
                    "Gripper commands will be no-ops."
                )
        else:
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
        # Re-check the control script periodically: it can drop out mid-session
        # (pendant program start, protective stop, another RTDE client), after
        # which servo calls are accepted but ignored.
        next_health_check = time.monotonic() + 1.0
        script_warned = False

        while self._control_running:
            # A blocking motion owns the robot; competing servo commands would
            # fight it and make the move land somewhere unpredictable.
            if self._blocking_motion:
                time.sleep(dt)
                next_time = time.monotonic()
                continue

            now_check = time.monotonic()
            if now_check >= next_health_check:
                next_health_check = now_check + 1.0
                try:
                    with self._rtde_lock:
                        running = self._rtde_c.isProgramRunning()
                except Exception:  # noqa: BLE001 - treated as "unknown, warn once"
                    running = False
                if not running and not script_warned:
                    script_warned = True
                    self._logger.error(
                        "UR5e RTDE control script stopped running; servo commands "
                        "are being ignored and the arm will not move. Check the "
                        "teach pendant for a protective stop or a program taking "
                        "over control."
                    )
                elif running and script_warned:
                    script_warned = False
                    self._logger.info("UR5e RTDE control script is running again.")

            with self._lock:
                if self._use_servo_l:
                    if self._incremental_mode:
                        target_delta = self._target_delta.copy()
                        current_smoothed_delta = self._smoothed_delta.copy()
                    else:
                        desired_pose = self._desired_pose.copy()
                else:
                    target_q = self._target_q.copy()

            # Smooth interpolation for servoL mode
            if self._use_servo_l:
                # Get current actual pose for smooth tracking
                try:
                    with self._rtde_lock:
                        current_pose = np.array(self._rtde_r.getActualTCPPose())
                except Exception:
                    current_pose = np.zeros(6)

                if self._incremental_mode:
                    # ✅ Incremental mode with smooth delta transition
                    # This prevents jerky motion when VLA output changes suddenly

                    # Smoothly interpolate the delta command
                    # When VLA outputs new delta, gradually transition to it
                    smoothed_delta = (
                        current_smoothed_delta +
                        self._delta_smooth_alpha * (target_delta - current_smoothed_delta)
                    )

                    # Store smoothed delta for next cycle
                    with self._lock:
                        self._smoothed_delta = smoothed_delta.copy()

                    # Apply smoothed delta to current pose
                    target_pose = current_pose.copy()

                    # Apply position delta (base frame, simple addition)
                    pos_delta = smoothed_delta[:3]
                    pos_delta_norm = np.linalg.norm(pos_delta)
                    if pos_delta_norm > self._max_pos_delta_per_step:
                        pos_delta = pos_delta / pos_delta_norm * self._max_pos_delta_per_step
                    target_pose[:3] += pos_delta

                    # Orientation delta by rotation composition, not addition on
                    # the axis-angle vector: adding rotvecs rotates about the
                    # wrong axis and unwinds near the 2*pi wrap.
                    rot_delta = smoothed_delta[3:6]
                    rot_delta_norm = np.linalg.norm(rot_delta)
                    if rot_delta_norm > self._max_rot_delta_per_step:
                        rot_delta = rot_delta / rot_delta_norm * self._max_rot_delta_per_step

                    if rot_delta_norm > 1e-10:
                        target_pose[3:6] = compose_rotation(
                            target_pose[3:6], rot_delta, self._rotation_frame
                        )
                else:
                    # Absolute target mode with smooth interpolation (legacy)
                    target_pose = current_pose.copy()
                    target_pose[:3] = current_pose[:3] + self._smooth_alpha * (desired_pose[:3] - current_pose[:3])
                    # Interpolate orientation through the relative rotation
                    # rather than lerping the rotvecs, which is not a rotation
                    # and misbehaves near the 2*pi wrap. The relative rotation is
                    # a tool-frame increment by construction (R_cur^-1 @ R_des),
                    # so it composes on the right independently of
                    # ``_rotation_frame``.
                    rel = (
                        Rot.from_rotvec(current_pose[3:6]).inv()
                        * Rot.from_rotvec(desired_pose[3:6])
                    ).as_rotvec()
                    target_pose[3:6] = compose_rotation(
                        current_pose[3:6], rel * self._smooth_alpha, frame="tool"
                    )

                # TCP safety box on the final target, so it holds in both modes.
                if self._ee_pose_limit_min is not None:
                    target_pose[:3] = np.clip(
                        target_pose[:3],
                        self._ee_pose_limit_min,
                        self._ee_pose_limit_max,
                    )

            # Send servo command (asynchronous position control). A raising or
            # silently-ignored servo call leaves the arm still, so surface the
            # failure instead of letting this thread die unnoticed.
            try:
                with self._rtde_lock:
                    if self._use_servo_l:
                        # servoL: Cartesian space control (direct TCP pose)
                        # servoL(pose, velocity, acceleration, dt, lookahead_time, gain)
                        self._rtde_c.servoL(
                            target_pose.tolist(),
                            0.5,  # velocity: Max TCP velocity scaling (m/s)
                            1.2,  # acceleration: Max TCP acceleration scaling (m/s²)
                            dt,
                            0.03,  # lookahead_time (reduced from 0.1 for faster response)
                            600,  # gain (increased from 300 for smoother control)
                        )
                    else:
                        # servoJ: Joint space control
                        # servoJ(q, velocity, acceleration, dt, lookahead_time, gain)
                        self._rtde_c.servoJ(
                            target_q.tolist(),
                            0.5,  # velocity: Max joint velocity scaling
                            0.5,  # acceleration: Max joint acceleration scaling
                            dt,
                            0.1,  # lookahead_time
                            300,  # gain
                        )
            except Exception as exc:  # noqa: BLE001 - keep the reason visible
                self._logger.error(
                    f"UR5e servo command failed, stopping the control loop: {exc}"
                )
                self._control_running = False
                break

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
            with self._rtde_lock:
                return self._rtde_c.isConnected() and self._rtde_r.isConnected()
        except Exception:
            return False

    def get_state(self) -> UR5eRobotState:
        """Compute and return the current robot state.

        Returns:
            UR5eRobotState: Current joint positions, velocities, TCP pose, etc.
        """
        state = UR5eRobotState()

        # One critical section for all reads so the fields describe the same
        # instant instead of being interleaved with servo traffic.
        with self._rtde_lock:
            joint_positions = self._rtde_r.getActualQ()
            joint_velocities = self._rtde_r.getActualQd()
            tcp_pose = self._rtde_r.getActualTCPPose()
            tcp_speed = self._rtde_r.getActualTCPSpeed()
            tcp_force = self._rtde_r.getActualTCPForce()

        state.joint_positions = np.array(joint_positions)
        state.joint_velocities = np.array(joint_velocities)
        state.tcp_pose = np.array(tcp_pose)
        state.tcp_velocity = np.array(tcp_speed)
        state.tcp_force = np.array(tcp_force)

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

    def set_target_tcp_pose(self, pose: np.ndarray):
        """Set target TCP pose for the controller (servoL mode).

        Args:
            pose: Target TCP pose (6,) as [x, y, z, rx, ry, rz] in base frame.
                  Position in meters, orientation in axis-angle radians.
        """
        with self._lock:
            self._desired_pose = pose.copy()  # Set desired pose for smooth interpolation

    def set_target_tcp_delta(self, delta: np.ndarray):
        """Set target TCP pose delta for incremental control (servoL mode).

        This is the preferred method when using VLA models that output pose deltas.
        It applies the delta directly to the current measured pose, avoiding
        integration drift and preventing large jumps.

        Args:
            delta: TCP pose delta (6,) as [dx, dy, dz, drx, dry, drz].
                   Position delta in meters, orientation delta in axis-angle radians.
                   This delta will be applied to the current pose at each control cycle.
        """
        with self._lock:
            self._target_delta = np.asarray(delta, dtype=np.float64).copy()

    def set_gripper_command(self, gripper_cmd: float, wait: bool = False):
        """Set gripper command (0 = close, 1 = open).

        Args:
            gripper_cmd: Gripper command in [0, 1].
            wait: If True, wait for gripper motion to complete before returning.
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

            if wait:
                time.sleep(0.5)  # Wait for gripper motion to complete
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
            with self._rtde_lock:
                q_near = np.array(self._rtde_r.getActualQ())
        pose_list = np.asarray(target_pose, dtype=np.float64).tolist()
        q_near_list = np.asarray(q_near, dtype=np.float64).tolist()

        # ur_rtde returns [] when the pose is unreachable.
        try:
            with self._rtde_lock:
                solution = self._rtde_c.getInverseKinematics(pose_list, q_near_list)
        except Exception as exc:  # noqa: BLE001
            self._logger.warning(f"IK call failed for pose {pose_list}: {exc}")
            return None
        if solution is None or len(solution) < 6:
            return None
        return np.array(solution[:6])

    def move_to_joint_positions(self, q: np.ndarray, velocity: float = 0.5, acceleration: float = 0.5):
        """Execute blocking move to target joint positions.

        Pauses the servo loop for the duration: ``moveJ`` and ``servoL`` are both
        motion commands, and interleaving them makes the move end somewhere
        between the two targets. On return the servo targets are re-synced to
        where the arm actually stopped, so the resumed loop holds that pose
        instead of yanking back to the pre-move target.

        Args:
            q: Target joint positions (6,) in radians.
            velocity: Joint velocity scaling [0, 1].
            acceleration: Joint acceleration scaling [0, 1].
        """
        self._blocking_motion = True
        try:
            with self._rtde_lock:
                self._rtde_c.servoStop()
                self._rtde_c.moveJ(q.tolist(), velocity, acceleration)
                reached_q = self._rtde_r.getActualQ()
                reached_pose = self._rtde_r.getActualTCPPose()
            with self._lock:
                self._target_q = np.array(reached_q)
                self._target_pose = np.array(reached_pose)
                self._desired_pose = np.array(reached_pose)  # Sync desired pose after blocking move
        finally:
            self._blocking_motion = False

    def stop(self):
        """Stop the controller and disconnect.

        Joining the control thread before touching the driver matters: tearing
        down the connection underneath an in-flight ``servoL`` is what leaves the
        control script running on the robot and the arm locked out for the next
        process.
        """
        self._control_running = False
        if self._control_thread.is_alive():
            self._control_thread.join(timeout=2.0)
            if self._control_thread.is_alive():
                self._logger.warning(
                    "UR5e control thread did not exit in time; disconnecting "
                    "anyway."
                )

        with self._rtde_lock:
            for label, call in (
                ("servoStop", self._rtde_c.servoStop),
                ("stopScript", self._rtde_c.stopScript),
                ("control disconnect", self._rtde_c.disconnect),
                ("receive disconnect", self._rtde_r.disconnect),
            ):
                # Keep going on failure: skipping a later step would strand the
                # RTDE connection and block the next run.
                try:
                    call()
                except Exception as exc:  # noqa: BLE001
                    self._logger.warning(f"UR5e {label} failed during stop: {exc}")

        # Disconnect gripper if connected
        if self._gripper is not None:
            try:
                if hasattr(self._gripper, 'disconnect'):
                    self._gripper.disconnect()
            except Exception as exc:  # noqa: BLE001
                self._logger.warning(f"Gripper disconnect failed during stop: {exc}")

        self._logger.info("UR5e controller stopped")

    def __del__(self):
        """Cleanup on deletion."""
        if hasattr(self, "_control_running") and self._control_running:
            self.stop()
