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

import time
from dataclasses import dataclass, field
from itertools import cycle
from typing import Optional

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation as R

from rlinf.envs.realworld.common.camera import BaseCamera, CameraInfo, create_camera
from rlinf.envs.realworld.common.pose_utils import (
    DEFAULT_ROTATION_FRAME,
    compose_rotation,
    validate_rotation_frame,
)
from rlinf.envs.realworld.common.video_player import VideoPlayer
from rlinf.scheduler import UR5eHWInfo, WorkerInfo
from rlinf.utils.logging import get_logger

from .ur5e_robot_state import UR5eRobotState

# UR5e joint limits (rad) from UR documentation.
# Joint ranges: [-2π, 2π] for most joints, shoulder lift: [-π, π]
_DEFAULT_JOINT_LIMIT_LOW = np.array([-6.28, -6.28, -3.14, -6.28, -6.28, -6.28])
_DEFAULT_JOINT_LIMIT_HIGH = np.array([6.28, 6.28, 3.14, 6.28, 6.28, 6.28])


@dataclass
class UR5eRobotConfig:
    """Configuration for :class:`UR5eEnv`.

    Hardware connection fields (``robot_ip``, etc.) are populated automatically
    from :class:`UR5eHWInfo` when ``None``.
    """

    robot_ip: Optional[str] = None
    """Robot IP address for RTDE connection (e.g., "192.168.1.10")."""

    camera_serials: Optional[list[str]] = None
    """Ordered list of camera serial numbers for observations."""

    camera_type: Optional[str] = None
    """Camera backend: "realsense" or "zed"."""

    camera_names: Optional[dict[str, str]] = None
    """Optional mapping from camera serial numbers to observation keys.
    Example: {"SERIAL1": "wrist_0", "SERIAL2": "wrist_1"}."""

    camera_fps: int = 15
    """Requested camera frame rate. Keep it above :attr:`step_frequency` so a
    camera never becomes the bottleneck of the control loop."""

    camera_resolution: tuple[int, int] = (640, 480)
    """Output frame size as ``(width, height)``.

    This is the size of the recorded frame, not a sensor window: the Basler
    backend opens the AOI to the full sensor and scales down to this size, so
    lowering it costs detail rather than field of view."""

    camera_exposure_time_us: Optional[float] = 50000.0
    """Fixed camera exposure time in microseconds; ``None`` uses auto exposure.

    Exposure time hard-caps the frame rate (a 234 ms exposure cannot exceed
    ~4 fps), so auto exposure on a dark view can silently drop a camera below
    the step rate. 50 ms sustains roughly 20 fps."""

    control_frequency: float = 500.0
    """Control loop frequency in Hz (UR RTDE standard: 500 Hz)."""

    action_mode: str = "delta_pose"
    """Action semantics for the first six action dimensions.

    ``"delta_pose"`` (default): TCP **pose increments** in the robot base frame,
    normalized to [-1, 1] and scaled by :attr:`pose_action_scale`. The env
    integrates the increment onto the measured TCP pose and solves IK to obtain
    joint targets, so a zero action means "hold position" — matching the Franka
    Cartesian-delta contract.

    ``"joint"``: absolute joint positions in radians (the legacy UR5e contract).
    Note that a zero action then commands every joint to 0 rad, so callers that
    pass a zero default action (e.g. ``collect_real_data.py`` when teleop is
    idle) must not use this mode on real hardware."""

    pose_action_scale: np.ndarray = field(
        default_factory=lambda: np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02])
    )
    """Per-axis increment applied at ``|action| == 1`` in ``"delta_pose"`` mode:
    ``[x, y, z, rx, ry, rz]`` in metres and radians per step. The defaults match
    the previous SpaceMouse teleop gains (``pos_scale`` 0.01 / ``rot_scale``
    0.02) so teleop feel and recorded action magnitudes carry over unchanged."""

    use_incremental_control: bool = True
    """Use incremental TCP control (apply delta directly to current pose) instead
    of absolute target pose control. Recommended for VLA models that output pose
    deltas, as it prevents integration drift and large jumps."""

    delta_smooth_alpha: float = 0.15
    """Smoothing factor for incremental delta changes (0-1).
    Lower values = smoother but slower response.
    Higher values = faster response but more jerky.
    Recommended: 0.1-0.2 for VLA control, 0.3-0.5 for keyboard teleop.
    Set to 1.0 to disable smoothing (instant response)."""

    max_tcp_delta_per_step_m: float = 0.02
    """Maximum TCP position delta per control step in incremental mode (meters).
    Acts as a safety limit to prevent large jumps. Default 2cm."""

    max_tcp_delta_per_step_rad: float = 0.1
    """Maximum TCP orientation delta per control step in incremental mode (radians).
    Acts as a safety limit to prevent large jumps. Default ~5.7 degrees."""

    rotation_frame: str = DEFAULT_ROTATION_FRAME
    """Frame the rotation part of a ``"delta_pose"`` action is expressed in.

    ``"tool"`` (default) composes the increment in the moving TCP frame, so
    ``drx`` rotates about the current tool x axis — the convention the reference
    teleop script (``Test_UR/test_ur5e_control_servoL.py``) uses and the one the
    default gains were tuned against. ``"base"`` composes in the fixed base
    frame instead. This one field drives the env, the controller and the
    SpaceMouse teleop wrapper, so all three stay consistent."""

    enable_gripper: bool = True
    """Whether a gripper is attached."""

    gripper_type: str = "robotiq_2f85"
    """Gripper type: "robotiq_2f85", "onrobot_rg2", or "parallel"."""

    gripper_port: Optional[str] = None
    """Serial device for the gripper Modbus link (e.g. "/dev/ttyUSB0").
    Required to actuate a real Robotiq gripper; when None the gripper is a
    no-op and proprio gripper_position mirrors the last command."""

    gripper_max_width: float = 0.085
    """Fully-open gripper width in metres (0.085 for the 2F-85, 0.140 for 2F-140)."""

    enable_camera_player: bool = True
    """Display a live camera window during episodes."""

    is_dummy: bool = False
    """When True, skip all hardware calls (useful for offline training)."""

    use_dense_reward: bool = False
    """Use distance-based dense reward instead of binary 0/1."""

    step_frequency: float = 10.0
    """Maximum environment steps per second."""

    # Target and reset poses.
    target_ee_pose: np.ndarray = field(
        default_factory=lambda: np.array([0.3, 0.0, 0.3, -3.14, 0.0, 0.0])
    )
    """Target end-effector pose [x, y, z, rx, ry, rz] (m / Euler XYZ rad).
    Used for reward computation."""

    reset_joint_qpos: list[float] = field(
        default_factory=lambda: [-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]
    )
    """Joint configuration to move to at the start of each episode."""

    joint_reset_qpos: list[float] = field(
        default_factory=lambda: [-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]
    )
    """Joint configuration for a full periodic joint reset."""

    joint_limit_low: np.ndarray = field(
        default_factory=lambda: _DEFAULT_JOINT_LIMIT_LOW.copy()
    )
    """Lower joint limits (6,) in radians used to clamp actions."""

    joint_limit_high: np.ndarray = field(
        default_factory=lambda: _DEFAULT_JOINT_LIMIT_HIGH.copy()
    )
    """Upper joint limits (6,) in radians used to clamp actions."""

    ee_pose_limit_min: Optional[list[float]] = None
    """Lower TCP-position safety box ``[x, y, z]`` (m) in the base frame.

    Clamped here on the absolute-target path and re-clamped by the controller on
    every Cartesian servo target, so the box holds in both
    ``use_incremental_control`` modes. ``None`` disables the box — recommended
    only for dummy/offline runs."""

    ee_pose_limit_max: Optional[list[float]] = None
    """Upper TCP-position safety box ``[x, y, z]`` (m); see
    :attr:`ee_pose_limit_min`."""

    max_num_steps: int = 100
    """Episode truncation horizon."""

    reward_threshold: np.ndarray = field(
        default_factory=lambda: np.array([0.02, 0.02, 0.02, 0.1, 0.1, 0.1])
    )
    """Per-axis tolerances [x, y, z, rx, ry, rz] for the success check (m, rad)."""

    binary_gripper_threshold: float = 0.5
    """Action magnitude threshold for open/close gripper transitions."""

    enable_gripper_penalty: bool = True
    """Subtract gripper_penalty from the reward on each gripper state change."""

    gripper_penalty: float = 0.1
    """Reward penalty per effective gripper action."""

    save_video_path: Optional[str] = None
    """Path to save episode videos. None disables saving."""

    joint_reset_cycle: int = 20000
    """Number of episode resets between full joint resets."""

    success_hold_steps: int = 1
    """Number of consecutive steps in the target zone required for success."""

    reward_scale: float = 1.0
    """Global scaling factor applied to all rewards (including gripper penalty)."""

    task_description: str = ""
    """Natural-language task description exposed to the rollout/policy stack."""

    def __post_init__(self):
        # YAML/override_cfg supplies plain lists; normalize the fields that the
        # env indexes or does array math on into numpy arrays so that both the
        # dataclass-default and the config-driven construction paths behave the
        # same way.
        self.target_ee_pose = np.asarray(self.target_ee_pose, dtype=np.float64)
        self.reward_threshold = np.asarray(self.reward_threshold, dtype=np.float64)
        self.joint_limit_low = np.asarray(self.joint_limit_low, dtype=np.float64)
        self.joint_limit_high = np.asarray(self.joint_limit_high, dtype=np.float64)
        self.pose_action_scale = np.asarray(self.pose_action_scale, dtype=np.float64)

        # YAML supplies a list; the camera backends index it as (width, height).
        self.camera_resolution = tuple(int(v) for v in self.camera_resolution)
        if len(self.camera_resolution) != 2 or min(self.camera_resolution) <= 0:
            raise ValueError(
                "camera_resolution must be (width, height) with positive "
                f"entries, got {self.camera_resolution!r}."
            )

        if self.action_mode not in ("delta_pose", "joint"):
            raise ValueError(
                f"action_mode must be 'delta_pose' or 'joint', got "
                f"{self.action_mode!r}."
            )
        if self.pose_action_scale.shape != (6,):
            raise ValueError(
                "pose_action_scale must have 6 entries [x, y, z, rx, ry, rz], "
                f"got shape {self.pose_action_scale.shape}."
            )
        validate_rotation_frame(self.rotation_frame)

        # The safety box is optional, but a half-specified box is a config bug:
        # silently ignoring one bound would ship an unclamped axis to hardware.
        if (self.ee_pose_limit_min is None) != (self.ee_pose_limit_max is None):
            raise ValueError(
                "ee_pose_limit_min and ee_pose_limit_max must both be set or "
                "both be None."
            )
        if self.ee_pose_limit_min is not None:
            self.ee_pose_limit_min = np.asarray(
                self.ee_pose_limit_min, dtype=np.float64
            )
            self.ee_pose_limit_max = np.asarray(
                self.ee_pose_limit_max, dtype=np.float64
            )
            if self.ee_pose_limit_min.shape != (3,):
                raise ValueError(
                    "ee_pose_limit_min/max must have 3 entries [x, y, z], got "
                    f"shape {self.ee_pose_limit_min.shape}."
                )
            if np.any(self.ee_pose_limit_min > self.ee_pose_limit_max):
                raise ValueError(
                    "ee_pose_limit_min must be elementwise <= ee_pose_limit_max, "
                    f"got min={self.ee_pose_limit_min}, "
                    f"max={self.ee_pose_limit_max}."
                )


class UR5eEnv(gym.Env):
    """Generic UR5e 6-DOF robot environment with end-effector delta control.

    This is the task-agnostic base env (hardware/control/observation/reward
    loop). Concrete tasks subclass it, set :attr:`CONFIG_CLS` to a task config,
    and override hooks such as :meth:`go_to_rest`.

    Action space:  Box((7,))
    Observation:   Dict{state: Dict{...}, frames: Dict{wrist_i: ...}}

    The meaning of the first six action dimensions follows
    :attr:`UR5eRobotConfig.action_mode`:

    * ``"delta_pose"`` (default) — ``[dx, dy, dz, drx, dry, drz, gripper]``.
      The pose increment is normalized to [-1, 1], scaled by
      ``pose_action_scale``, integrated onto the measured TCP pose in the base
      frame, clamped to the optional TCP safety box, and converted to joint
      targets by inverse kinematics on the controller. A zero action holds the
      current pose. This matches the Franka Cartesian-delta contract.
    * ``"joint"`` — ``[q1, ..., q6, gripper]`` absolute joint positions in
      radians, bounded by the configured joint limits (legacy contract).

    The seventh element is a binary open/close gripper command (in [-1, 1])
    using binary_gripper_threshold.

    Reward is computed in Cartesian space by comparing the TCP pose
    to target_ee_pose.
    """

    #: Config subclass used when building from ``override_cfg``. Task-specific
    #: envs override this the same way Franka tasks set ``CONFIG_CLS``.
    CONFIG_CLS: type[UR5eRobotConfig] = UR5eRobotConfig

    def __init__(
        self,
        worker_info: Optional[WorkerInfo] = None,
        hardware_info: Optional[UR5eHWInfo] = None,
        env_idx: int = 0,
        config: Optional[UR5eRobotConfig] = None,
        override_cfg: Optional[dict] = None,
    ):
        if config is None:
            # Config-driven path (gym.make via the task factory): build the
            # dataclass from the resolved override_cfg mapping.
            config = self.CONFIG_CLS(**(override_cfg or {}))
        elif override_cfg:
            raise ValueError(
                "Pass either `config` or `override_cfg` to UR5eEnv, not both."
            )

        self._logger = get_logger()
        self.config = config
        self.task_description = config.task_description
        self.hardware_info = hardware_info
        self.env_idx = env_idx
        self.node_rank = 0
        self.env_worker_rank = 0
        if worker_info is not None:
            self.node_rank = worker_info.cluster_node_rank
            self.env_worker_rank = worker_info.rank

        self._state = UR5eRobotState()
        self._num_steps = 0
        self._joint_reset_cycle = cycle(range(self.config.joint_reset_cycle))
        next(self._joint_reset_cycle)
        self._success_hold_counter = 0
        self._ik_failure_count = 0
        # Set on reset, but delta_pose IK reads it before the first gripper
        # command, so seed it for callers that step without resetting first.
        self._prev_gripper_state = 0

        if not self.config.is_dummy:
            self._setup_hardware()

        if self.config.camera_serials is None:
            self.config.camera_serials = []
        if not self.config.camera_serials:
            self._logger.info(
                "No camera serials configured. "
                "Observations will not contain camera frames."
            )

        self._init_action_obs_spaces()

        if self.config.is_dummy:
            return

        # Wait for the robot to be ready.
        start_time = time.time()
        while not self._controller.is_robot_up().wait()[0]:
            time.sleep(0.5)
            if time.time() - start_time > 30:
                self._logger.warning(
                    f"Waited {time.time() - start_time:.0f}s for UR5e to be ready."
                )

        self._logger.info(f"UR5eEnv {self.env_idx} initialized successfully")

    def _setup_hardware(self):
        """Initialize robot controller and cameras."""
        from .ur5e_controller import UR5eController

        # Populate config from hardware_info if needed.
        if self.hardware_info is not None:
            if self.config.robot_ip is None:
                self.config.robot_ip = self.hardware_info.robot_ip
            if self.config.camera_serials is None:
                self.config.camera_serials = self.hardware_info.camera_serials
            if self.config.camera_type is None:
                self.config.camera_type = self.hardware_info.camera_type

        # Launch controller.
        controller_node_rank = (
            self.hardware_info.controller_node_rank
            if self.hardware_info is not None
            else self.node_rank
        )
        self._controller = UR5eController.launch_controller(
            robot_ip=self.config.robot_ip,
            control_frequency=self.config.control_frequency,
            env_idx=self.env_idx,
            node_rank=controller_node_rank,
            worker_rank=self.env_worker_rank,
            gripper_type=(
                self.config.gripper_type if self.config.enable_gripper else None
            ),
            gripper_port=(
                self.config.gripper_port if self.config.enable_gripper else None
            ),
            gripper_max_width=self.config.gripper_max_width,
            delta_smooth_alpha=self.config.delta_smooth_alpha,
            max_tcp_delta_per_step_m=self.config.max_tcp_delta_per_step_m,
            max_tcp_delta_per_step_rad=self.config.max_tcp_delta_per_step_rad,
            # The controller re-applies the safety box on every servo target:
            # the env-side clamp below only covers the absolute-target path.
            ee_pose_limit_min=(
                None
                if self.config.ee_pose_limit_min is None
                else np.asarray(self.config.ee_pose_limit_min).tolist()
            ),
            ee_pose_limit_max=(
                None
                if self.config.ee_pose_limit_max is None
                else np.asarray(self.config.ee_pose_limit_max).tolist()
            ),
            rotation_frame=self.config.rotation_frame,
        )

        # Initialize cameras.
        self._cameras: list[BaseCamera] = []
        for serial in self.config.camera_serials:
            # Determine camera name from camera_names mapping if available
            camera_name = (
                self.config.camera_names.get(serial, f"camera_{serial}")
                if self.config.camera_names
                else f"camera_{serial}"
            )
            camera_info = CameraInfo(
                name=camera_name,
                serial_number=serial,
                camera_type=self.config.camera_type,
                resolution=self.config.camera_resolution,
                fps=self.config.camera_fps,
                exposure_time_us=self.config.camera_exposure_time_us,
            )
            camera = create_camera(camera_info)
            camera.open()  # Start frame capturing thread
            self._cameras.append(camera)

        # Video player for live visualization.
        if self.config.enable_camera_player and self._cameras:
            self._video_player = VideoPlayer()
        else:
            self._video_player = None

        # Frame fallback state: a stalled camera reuses its last frame rather
        # than stalling the control loop.
        self._last_frames: dict[str, np.ndarray] = {}
        self._camera_misses: dict[str, int] = {}
        self._camera_last_log: dict[str, float] = {}
        self._camera_log_interval_s = 10.0
        # Wait at most one step period for a frame. The 5 s default would let a
        # single slow camera stretch each step into seconds, which reads as an
        # unresponsive arm during teleop.
        self._camera_frame_timeout_s = max(1.0 / self.config.step_frequency, 0.05)

    def _init_action_obs_spaces(self):
        """Initialize action and observation spaces."""
        if self.config.action_mode == "delta_pose":
            # [dx, dy, dz, drx, dry, drz, gripper], normalized increments.
            low = -np.ones(7)
            high = np.ones(7)
        else:
            # [q1, ..., q6, gripper] absolute joint positions.
            low = np.concatenate([self.config.joint_limit_low, [-1.0]])
            high = np.concatenate([self.config.joint_limit_high, [1.0]])
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        # Observation space.
        state_space = gym.spaces.Dict(
            {
                "tcp_pose": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
                ),
                "tcp_velocity": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
                ),
                "tcp_force": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
                ),
                "gripper_position": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
            }
        )

        # Frame space. Cameras are configured to output camera_resolution, so
        # the space follows it rather than a hardcoded size.
        cam_w, cam_h = self.config.camera_resolution
        frames_space = gym.spaces.Dict({})
        for i, cam in enumerate(self._cameras if not self.config.is_dummy else []):
            frames_space.spaces[f"wrist_{i}"] = gym.spaces.Box(
                low=0, high=255, shape=(cam_h, cam_w, 3), dtype=np.uint8
            )

        self.observation_space = gym.spaces.Dict(
            {"state": state_space, "frames": frames_space}
        )

    def reset(self, seed=None, options=None):
        """Reset the environment to the initial state."""
        super().reset(seed=seed)

        if self.config.is_dummy:
            return self._get_dummy_obs(), {}

        # Periodic full joint reset.
        joint_reset = next(self._joint_reset_cycle) == 0
        self.go_to_rest(joint_reset=joint_reset)

        # Update state.
        self._state = self._read_state()
        self._num_steps = 0
        self._success_hold_counter = 0
        self._ik_failure_count = 0
        self._prev_gripper_state = self._state.gripper_state

        obs = self._get_obs()
        return obs, {}

    def go_to_rest(self, joint_reset: bool = False):
        """Move the arm to its per-episode rest configuration.

        Task subclasses override this to add task-specific pre-reset motion
        (e.g. lifting the tool clear of the workpiece before homing), mirroring
        the Franka ``go_to_rest`` pattern.

        Args:
            joint_reset: When True, first run a full periodic joint reset to
                ``joint_reset_qpos`` before moving to ``reset_joint_qpos``.
        """
        # Open gripper at the start of reset to avoid collisions/interference
        self._controller.set_gripper_command(1.0, wait=True)

        if joint_reset:
            self._controller.move_to_joint_positions(
                np.array(self.config.joint_reset_qpos), velocity=0.3, acceleration=0.3
            ).wait()

        # Move to the per-episode reset pose.
        self._controller.move_to_joint_positions(
            np.array(self.config.reset_joint_qpos), velocity=0.5, acceleration=0.5
        ).wait()

    def _integrate_delta_pose(self, delta: np.ndarray) -> np.ndarray:
        """Integrate a scaled TCP increment onto the measured TCP pose.

        Args:
            delta: Unnormalized increment ``[dx, dy, dz, drx, dry, drz]`` in
                metres and radians (already multiplied by
                ``pose_action_scale``).

        Returns:
            Target TCP pose ``[x, y, z, rx, ry, rz]`` (m, axis-angle rad) in the
            base frame, clamped to the TCP safety box when one is configured.
        """
        target_pose = np.asarray(self._state.tcp_pose, dtype=np.float64).copy()
        target_pose[:3] = target_pose[:3] + delta[:3]

        # Rotation increment composed onto the current orientation in the frame
        # ``config.rotation_frame`` names — the same convention the controller's
        # servo loop and the SpaceMouse teleop wrapper read, so the two action
        # paths (incremental vs absolute target) feel identical.
        target_pose[3:6] = compose_rotation(
            target_pose[3:6], delta[3:6], self.config.rotation_frame
        )

        if self.config.ee_pose_limit_min is not None:
            target_pose[:3] = np.clip(
                target_pose[:3],
                self.config.ee_pose_limit_min,
                self.config.ee_pose_limit_max,
            )
        return target_pose

    def _delta_pose_to_joint(self, action: np.ndarray) -> np.ndarray:
        """Map a normalized TCP increment to absolute joint targets via IK.

        Args:
            action: First six entries of the env action, normalized to [-1, 1].

        Returns:
            Target joint positions (6,) in radians, clamped to the joint limits.
            Falls back to the measured joints when IK finds no solution, so an
            unreachable request holds the arm still instead of jumping.
        """
        q_current = np.asarray(self._state.joint_positions, dtype=np.float64)

        delta = np.asarray(action[:6], dtype=np.float64) * self.config.pose_action_scale
        target_pose = self._integrate_delta_pose(delta)

        q_target = self._controller.compute_ik(target_pose, q_current).wait()[0]
        if q_target is None:
            self._ik_failure_count += 1
            self._logger.warning(
                f"IK found no solution for target TCP pose {target_pose}; "
                "holding current joint positions "
                f"(failures this episode: {self._ik_failure_count})."
            )
            return q_current

        return np.clip(
            np.asarray(q_target, dtype=np.float64),
            self.config.joint_limit_low,
            self.config.joint_limit_high,
        )

    def step(self, action):
        """Execute one environment step.

        Args:
            action: 7-D action. In ``"delta_pose"`` mode
                ``[dx, dy, dz, drx, dry, drz, gripper]`` — normalized TCP
                increments in the base frame. In ``"joint"`` mode
                ``[q1, ..., q6, gripper]`` — absolute joint positions (rad).
        """
        if self.config.is_dummy:
            return self._get_dummy_obs(), 0.0, False, False, {}

        action = np.clip(
            np.asarray(action, dtype=np.float64).reshape(-1),
            self.action_space.low,
            self.action_space.high,
        )
        gripper_cmd = action[6]

        if self.config.action_mode == "delta_pose":
            # Scale the normalized action to physical units
            delta = action[:6] * self.config.pose_action_scale

            if self.config.use_incremental_control:
                # ✅ Incremental mode: send delta directly to controller
                # Controller will apply it to the current measured pose
                # This prevents integration drift and large jumps
                self._controller.set_target_tcp_delta(delta).wait()
            else:
                # Legacy absolute target mode: integrate delta to target pose
                target_pose = self._integrate_delta_pose(delta)
                self._controller.set_target_tcp_pose(target_pose).wait()
        else:
            # Joint mode: absolute joint positions
            target_q = np.clip(
                action[:6],
                self.config.joint_limit_low,
                self.config.joint_limit_high,
            )
            self._controller.set_target_joint_positions(target_q).wait()

        # Gripper control. Symmetric dead zone, matching the Franka and gim_arm
        # convention: only |cmd| >= threshold commands a state, so a neutral 0.0
        # (e.g. the placeholder action a teleop collect loop steps with) holds
        # the gripper where it is instead of reading as "close".
        threshold = self.config.binary_gripper_threshold
        if gripper_cmd >= threshold:
            gripper_state = 1
        elif gripper_cmd <= -threshold:
            gripper_state = 0
        else:
            gripper_state = self._prev_gripper_state
        if gripper_state != self._prev_gripper_state:
            self._controller.set_gripper_command(float(gripper_state)).wait()
            self._prev_gripper_state = gripper_state

        # Rate limiting.
        time.sleep(1.0 / self.config.step_frequency)

        # Update state.
        self._state = self._read_state()
        self._num_steps += 1

        # Compute reward.
        reward, success = self._compute_reward()

        # Check termination.
        truncated = self._num_steps >= self.config.max_num_steps
        terminated = success

        obs = self._get_obs()
        info = {
            "success": success,
            "is_success": success,
            "ik_failures": self._ik_failure_count,
        }

        return obs, reward, terminated, truncated, info

    def get_tcp_pose(self) -> np.ndarray:
        """Return the freshly-read TCP pose ``[x, y, z, rx, ry, rz]``.

        Mirrors the Franka accessor so Cartesian teleop wrappers can query the
        pose without reaching into private attributes.
        """
        self._state = self._read_state()
        return self._state.tcp_pose

    def get_action_scale(self) -> np.ndarray:
        """Return the per-axis TCP increment scale used in ``"delta_pose"`` mode."""
        return self.config.pose_action_scale

    def _log_camera_misses(
        self, key: str, cam_name: str, exc: BaseException, reused: bool
    ) -> None:
        """Report dropped camera frames at most once per interval, with a count.

        A camera slower than ``step_frequency`` misses frames on most steps, so
        logging each one buries the rest of the run.
        """
        now = time.monotonic()
        last = self._camera_last_log.get(key, 0.0)
        if now - last < self._camera_log_interval_s:
            return
        self._camera_last_log[key] = now
        count = self._camera_misses.get(key, 0)
        detail = f"{type(exc).__name__}" + (f": {exc}" if str(exc) else "")
        self._logger.warning(
            f"Camera {key} ({cam_name}) missed {count} frame(s) so far "
            f"(latest: {detail}, waited {self._camera_frame_timeout_s:.2f}s). "
            + (
                "Reusing the last frame; the recorded stream will hold stale "
                "frames for this view."
                if reused
                else "No previous frame to reuse; this view is missing from the "
                "observation."
            )
        )

    def _read_state(self) -> UR5eRobotState:
        """Fetch robot state with writable arrays.

        ``get_state()`` crosses a Ray actor boundary, so the arrays come back as
        zero-copy views into the object store and are flagged read-only. SciPy's
        ``Rotation`` constructors take a typed memoryview and reject those, so
        copy the arrays once here rather than at each call site.
        """
        state = self._controller.get_state().wait()[0]
        for name in (
            "joint_positions",
            "joint_velocities",
            "tcp_pose",
            "tcp_velocity",
            "tcp_force",
        ):
            arr = getattr(state, name, None)
            if isinstance(arr, np.ndarray) and not arr.flags.writeable:
                setattr(state, name, arr.copy())
        return state

    def _compute_reward(self):
        """Compute reward based on TCP pose error."""
        tcp_pose = self._state.tcp_pose
        target_pose = self.config.target_ee_pose

        # Position error.
        pos_error = np.linalg.norm(tcp_pose[:3] - target_pose[:3])

        # Orientation error (axis-angle distance).
        tcp_rot = R.from_rotvec(tcp_pose[3:])
        target_rot = R.from_rotvec(target_pose[3:])
        rot_error = (tcp_rot.inv() * target_rot).magnitude()

        # Check success.
        pos_success = pos_error < self.config.reward_threshold[0]
        rot_success = rot_error < self.config.reward_threshold[3]
        success = pos_success and rot_success

        if success:
            self._success_hold_counter += 1
        else:
            self._success_hold_counter = 0

        success = self._success_hold_counter >= self.config.success_hold_steps

        # Compute reward.
        if self.config.use_dense_reward:
            reward = -pos_error - 0.1 * rot_error
        else:
            reward = 1.0 if success else 0.0

        # Gripper penalty.
        if self.config.enable_gripper_penalty:
            if self._state.gripper_state != getattr(self, "_prev_gripper_state", 0):
                reward -= self.config.gripper_penalty

        # Apply global reward scaling.
        reward *= self.config.reward_scale

        return reward, success

    def _get_obs(self):
        """Get current observation."""
        state_dict = {
            "tcp_pose": self._state.tcp_pose.astype(np.float32),
            "tcp_velocity": self._state.tcp_velocity.astype(np.float32),
            "tcp_force": self._state.tcp_force.astype(np.float32),
            "gripper_position": np.array(
                [self._state.gripper_position], dtype=np.float32
            ),
        }

        # Capture camera frames. A camera that stalls or dies must not block the
        # control loop: reuse its previous frame so the step keeps its cadence.
        # A camera that is merely slower than the step rate misses frames
        # intermittently, so report a rate-limited summary instead of one line
        # per miss.
        frames_dict = {}
        for i, cam in enumerate(self._cameras):
            key = f"wrist_{i}"
            try:
                frame = cam.get_frame(timeout=self._camera_frame_timeout_s)
            except Exception as exc:  # noqa: BLE001 - any failure falls back
                frame = self._last_frames.get(key)
                self._camera_misses[key] = self._camera_misses.get(key, 0) + 1
                self._log_camera_misses(key, cam.name, exc, frame is not None)
            if frame is not None:
                frames_dict[key] = frame
                self._last_frames[key] = frame

        # Display in video player.
        if self._video_player is not None and frames_dict:
            self._video_player.put_frame(frames_dict)

        return {"state": state_dict, "frames": frames_dict}

    def _get_dummy_obs(self):
        """Return dummy observation for offline training."""
        state_dict = {
            "tcp_pose": np.zeros(6, dtype=np.float32),
            "tcp_velocity": np.zeros(6, dtype=np.float32),
            "tcp_force": np.zeros(6, dtype=np.float32),
            "gripper_position": np.array([0.0], dtype=np.float32),
        }
        return {"state": state_dict, "frames": {}}

    def close(self):
        """Cleanup resources."""
        if hasattr(self, "_controller") and self._controller is not None:
            self._controller.stop().wait()
        if hasattr(self, "_cameras"):
            for cam in self._cameras:
                cam.close()
        if hasattr(self, "_video_player") and self._video_player is not None:
            self._video_player.stop()
