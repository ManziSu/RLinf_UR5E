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

"""SpaceMouse teleoperation with keyboard-based start/end control and port selection.

This wrapper combines:
- SpaceMouse continuous control for smooth, natural arm movements
- Keyboard-based recording control (start/end) and port selection
- Compatible with both "delta_pose" and "joint" action modes

Key bindings:
* 'v'       — Start rec (shows port menu) or abort current rec
* '1-4'     — Select port number (only after pressing 'v' in pre-rec phase)
* 'b' (rec) — Bump segment_id, debounced at 1 s
* 'n' (rec) — End with reward=1, terminated=True
* 'x'       — Request an early exit; press 'x' again to confirm
* 'r'       — Request a home reset; press 'r' again to confirm

SpaceMouse:
- Continuous XYZ translation plus the rotation axes ``rotation_axes`` frees
  (default ``"z"``: yaw only, roll and pitch locked)
- Left button: close gripper
- Right button: open gripper
"""

import math
import time
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType

from rlinf.envs.realworld.common.keyboard.keyboard_listener import KeyboardListener
from rlinf.envs.realworld.common.pose_utils import (
    DEFAULT_ROTATION_FRAME,
    build_rotation_axis_mask,
    compose_rotation,
    validate_rotation_frame,
)
from rlinf.envs.realworld.common.spacemouse.spacemouse_expert import SpaceMouseExpert
from rlinf.utils.logging import get_logger


def _sample_gripper_action(is_open: bool) -> float:
    """Binary gripper command in UR5e action convention (+1 open, -1 closed).

    ``UR5eEnv.step`` applies a symmetric dead zone: only ``|cmd| >=
    binary_gripper_threshold`` (default 0.5) commands a state, anything in
    between holds the current one. A 0.0 "closed" command would therefore land
    in the dead zone and never actuate, so closing must be a negative command.
    """
    return 1.0 if is_open else -1.0


class SpacemouseWithKeyboardStartEnd(gym.Wrapper):
    """SpaceMouse teleoperation with keyboard start/end control.

    Args:
        env: The (unwrapped or lightly wrapped) UR5e env exposing ``config``,
            ``_state`` (with ``tcp_pose`` and ``joint_positions``) and — in
            ``"joint"`` mode — ``_controller`` with a ``compute_ik`` method.
        pos_scale: Metres of TCP translation per unit SpaceMouse deflection per
            step. Tuned for fine manipulation control.
        rot_scale: Radians of TCP rotation per unit SpaceMouse deflection per step.
        gripper_enabled: Whether the SpaceMouse buttons drive the gripper.
        rotation_axes: Which rotation axes the SpaceMouse may drive, in the
            frame ``config.rotation_frame`` names. Defaults to ``"z"`` — yaw
            only, roll and pitch locked. Pass ``"xyz"`` for full 6-DOF; see
            ``rlinf.envs.realworld.common.pose_utils.build_rotation_axis_mask``
            for the accepted forms. Translation is never masked.
        enable_port_selection: Whether to enable port selection menu.
        intervene_hold_s: Seconds to keep routing SpaceMouse control after the
            last nonzero input.
    """

    SEGMENT_DEBOUNCE_S = 1.0
    PEDAL_DEBOUNCE_S = 0.2
    EXIT_CONFIRM_WINDOW_S = 5.0
    HOME_RESET_CONFIRM_WINDOW_S = 3.0

    # Port number options
    PORT_OPTIONS = [1, 2, 3, 4]
    PORT_TASK_TEMPLATES = {
        1: "pull out the peg from the port to the left of port 2",
        2: "pull out peg from port 2",
        3: "pull out peg from port 3",
        4: "pull out the peg from the port to the right of port 3",
    }

    def __init__(
        self,
        env: gym.Env,
        pos_scale: float = 0.01,
        rot_scale: float = 0.02,
        gripper_enabled: bool = True,
        rotation_axes: str = "z",
        enable_port_selection: bool = True,
        intervene_hold_s: float = 0.5,
    ):
        super().__init__(env)

        # SpaceMouse setup
        self.expert = SpaceMouseExpert()
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.gripper_enabled = gripper_enabled
        self.rotation_axes = rotation_axes
        self._rot_mask = build_rotation_axis_mask(rotation_axes)
        self.intervene_hold_s = intervene_hold_s

        config = env.get_wrapper_attr("config")
        self.action_mode = getattr(config, "action_mode", "delta_pose")
        # Follow the env's rotation convention rather than hardcoding one, so
        # joint mode (composed here) and delta_pose mode (composed in the
        # controller) feel the same.
        self.rotation_frame = validate_rotation_frame(
            getattr(config, "rotation_frame", DEFAULT_ROTATION_FRAME)
        )
        # Physical teleop step / env normalization step -> action units
        env_scale = np.asarray(
            getattr(config, "pose_action_scale", np.ones(6)), dtype=np.float64
        )
        self._env_pose_scale = np.where(np.abs(env_scale) < 1e-12, 1.0, env_scale)

        self.last_intervene = 0.0
        self.left, self.right = False, False
        self.gripper_action = _sample_gripper_action(is_open=True)

        # Keyboard setup for start/end control
        self.listener = KeyboardListener()
        self._recording = False
        self._waiting_for_port = False
        self._selected_port = None
        self._current_task_description = "pull out peg from port 2"  # Default
        self._last_segment_ts = -math.inf
        self._last_press_ts: dict[str, float] = {}
        self._enable_port_selection = enable_port_selection
        self._exit_armed_ts = -math.inf
        self._exit_confirmed = False
        # Home reset request state; does NOT latch — cleared once the runner has
        # seen it on info, so one double-tap triggers exactly one reset.
        self._home_reset_armed_ts = -math.inf
        self._home_reset_confirmed = False
        self.logger = get_logger()

    def reset(self, *, seed=None, options=None):
        # Reset SpaceMouse state
        self.last_intervene = 0.0
        self.left, self.right = False, False
        self.gripper_action = _sample_gripper_action(is_open=True)

        # Reset keyboard state
        self._recording = False
        self._waiting_for_port = False
        self._last_segment_ts = -math.inf
        self._last_press_ts.clear()
        self.listener.pop_pressed_keys()

        obs, info = self.env.reset(seed=seed, options=options)

        # Pass dynamic task description through info
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description

        return obs, info

    # These helpers must not be named after the attributes they fetch:
    # ``get_wrapper_attr`` checks this object's ``__dir__()`` first, so a method
    # named ``_controller`` would shadow the env's ``_controller`` and hand back
    # the bound method instead of the controller.
    def _get_state(self):
        """Fetch the latest robot state from the wrapped env."""
        return self.get_wrapper_attr("_state")

    def _get_controller(self):
        return self.get_wrapper_attr("_controller")

    def _integrate_pose(
        self, tcp_pose: np.ndarray, lin_vel: np.ndarray, ang_vel: np.ndarray
    ) -> np.ndarray:
        """Apply a Cartesian delta to a TCP pose [x,y,z, rx,ry,rz] (axis-angle).

        Translation is added in the base frame; the rotation increment is
        composed in the frame the env's ``rotation_frame`` names, matching the
        controller's ``delta_pose`` path.
        """
        target = np.array(tcp_pose, dtype=np.float64)
        target[:3] = target[:3] + lin_vel * self.pos_scale

        target[3:6] = compose_rotation(
            target[3:6], ang_vel * self.rot_scale, self.rotation_frame
        )
        return target

    def _teleop_action(self, policy_action: np.ndarray):
        """Return (action, replaced) — the SpaceMouse action or policy action if idle."""
        expert_a, buttons = self.expert.get_action()
        self.left, self.right = bool(buttons[0]), bool(buttons[1])

        lin_vel = np.asarray(expert_a[:3], dtype=np.float64)
        # Zero the locked rotation axes before the idle check, so twisting a
        # locked axis does not latch an intervention that commands no motion.
        ang_vel = np.asarray(expert_a[3:6], dtype=np.float64) * self._rot_mask

        moving = np.linalg.norm(np.concatenate([lin_vel, ang_vel])) > 0.001
        if moving or self.left or self.right:
            self.last_intervene = time.time()

        if self.gripper_enabled:
            # Log only on a state change: at 10 Hz a held button would otherwise
            # flood the collection log and bury the recording events.
            if self.left:  # close
                if self.gripper_action > 0:
                    self.logger.info("🤏 夹爪关闭 (SpaceMouse 左键)")
                self.gripper_action = _sample_gripper_action(is_open=False)
            elif self.right:  # open
                if self.gripper_action < 0:
                    self.logger.info("✋ 夹爪打开 (SpaceMouse 右键)")
                self.gripper_action = _sample_gripper_action(is_open=True)

        if time.time() - self.last_intervene >= self.intervene_hold_s:
            return policy_action, False

        if self.action_mode == "delta_pose":
            # The env integrates the increment and solves IK
            delta = np.concatenate(
                [lin_vel * self.pos_scale, ang_vel * self.rot_scale]
            )
            normalized = np.clip(delta / self._env_pose_scale, -1.0, 1.0)
            action = np.concatenate(
                [
                    normalized.astype(np.float32),
                    [np.float32(self.gripper_action)],
                ]
            )
            return action, True

        # Joint mode: integrate and solve IK here
        state = self._get_state()
        tcp_pose = np.asarray(state.tcp_pose, dtype=np.float64)
        q_cur = np.asarray(state.joint_positions, dtype=np.float64)

        target_pose = self._integrate_pose(tcp_pose, lin_vel, ang_vel)

        q_target = self._get_controller().compute_ik(target_pose, q_cur).wait()[0]
        if q_target is None:
            # Unreachable pose — hold the current joints
            q_target = q_cur

        action = np.concatenate(
            [np.asarray(q_target, dtype=np.float32), [np.float32(self.gripper_action)]]
        )
        return action, True

    def _show_port_menu(self):
        """Display port selection menu in console."""
        self.logger.info("\n" + "="*60)
        self.logger.info("📍 请选择要拔出peg的端口号:")
        self.logger.info("="*60)
        for port in self.PORT_OPTIONS:
            self.logger.info(f"  按 [{port}] - {self.PORT_TASK_TEMPLATES[port]}")
        self.logger.info("="*60 + "\n")

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        # Get SpaceMouse action
        spacemouse_action, replaced = self._teleop_action(np.asarray(action))

        # Execute action
        obs, reward, terminated, truncated, info = self.env.step(spacemouse_action)

        # Keyboard owns episode boundaries
        terminated = False
        truncated = False

        record_reset = False
        segment_advance = False
        event: str | None = None

        # Process keyboard events
        for key in self.listener.pop_pressed_keys():
            now = time.monotonic()

            # Exit confirmation
            if key == "x":
                if self._exit_confirmed:
                    continue
                if now - self._exit_armed_ts <= self.EXIT_CONFIRM_WINDOW_S:
                    self._exit_confirmed = True
                    event = "exit_confirmed"
                    self.logger.info("🛑 已确认提前退出，正在收尾并保存数据…")
                else:
                    self._exit_armed_ts = now
                    event = "exit_request"
                    self.logger.info(
                        "⚠️  再次按 [X] 确认提前退出采集"
                        f"（{self.EXIT_CONFIRM_WINDOW_S:.0f} 秒内有效），"
                        "按其他键取消。"
                    )
                continue

            # 'r' for home reset: same double-tap confirmation pattern as 'x',
            # and likewise skipping the pedal debounce so a deliberate quick
            # double-tap still registers as two presses.
            if key == "r":
                if self._home_reset_confirmed:
                    # Already armed for this step; wait for the runner to consume it.
                    continue
                if now - self._home_reset_armed_ts <= self.HOME_RESET_CONFIRM_WINDOW_S:
                    self._home_reset_confirmed = True
                    self._home_reset_armed_ts = -math.inf
                    event = "home_reset_confirmed"
                    self.logger.info("🏠 已确认重置到home姿态，机械臂正在移动…")
                else:
                    self._home_reset_armed_ts = now
                    event = "home_reset_request"
                    self.logger.info(
                        "⚠️  再次按 [R] 确认重置机械臂到home姿态"
                        f"（{self.HOME_RESET_CONFIRM_WINDOW_S:.0f} 秒内有效），"
                        "按其他键取消。"
                    )
                continue

            # Any other key cancels pending exit or home reset requests
            if self._exit_armed_ts != -math.inf and not self._exit_confirmed:
                self._exit_armed_ts = -math.inf
                self.logger.info("↩️  已取消提前退出请求")
            if (
                self._home_reset_armed_ts != -math.inf
                and not self._home_reset_confirmed
            ):
                self._home_reset_armed_ts = -math.inf
                self.logger.info("↩️  已取消home重置请求")

            # Anti-bounce
            if now - self._last_press_ts.get(key, -math.inf) < self.PEDAL_DEBOUNCE_S:
                continue
            self._last_press_ts[key] = now

            # Handle port selection mode
            if self._waiting_for_port and key in ['1', '2', '3', '4']:
                port_num = int(key)
                self._selected_port = port_num
                self._current_task_description = self.PORT_TASK_TEMPLATES[port_num]
                self._waiting_for_port = False
                self._recording = True
                record_reset = True
                event = "start"
                self._last_segment_ts = -math.inf

                self.logger.info(f"✅ 已选择端口 {port_num}: {self._current_task_description}")
                continue

            if key == "v":
                if self._recording:
                    # Abort current recording
                    event = "abort"
                    self._recording = False
                    self._waiting_for_port = False
                    record_reset = True
                    self._last_segment_ts = -math.inf
                    self.logger.info("🚫 录制已中止")
                else:
                    # Start recording - show port selection menu
                    if self._enable_port_selection:
                        self._waiting_for_port = True
                        self._show_port_menu()
                    else:
                        # Direct start without port selection
                        event = "start"
                        self._recording = True
                        record_reset = True
                        self._last_segment_ts = -math.inf

            elif key == "b" and self._recording:
                if now - self._last_segment_ts >= self.SEGMENT_DEBOUNCE_S:
                    event = "segment"
                    segment_advance = True
                    self._last_segment_ts = now

            elif key == "n" and self._recording:
                event = "end_success"
                reward = 1.0
                terminated = True
                self.logger.info(f"✅ 录制完成 - 端口 {self._selected_port}")
                break

        # Inject task description and SpaceMouse intervention info
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description

        # Add keyboard control info
        info["pre_record"] = not self._recording
        info["record_reset"] = record_reset
        info["keyboard_phase"] = "rec" if self._recording else "pre"
        info["keyboard_event"] = event
        info["segment_advance"] = segment_advance
        info["exit_requested"] = self._exit_confirmed
        info["home_reset_requested"] = self._home_reset_confirmed

        # One-shot flag: the exit flag latches on purpose so the runner still
        # sees it while wrapping up, but a home reset must fire only once per
        # double-tap.
        if self._home_reset_confirmed:
            self._home_reset_confirmed = False

        # Add SpaceMouse intervention info
        if replaced:
            info["intervene_action"] = spacemouse_action
        info["intervene_flag"] = replaced
        info["left"] = self.left
        info["right"] = self.right

        return obs, reward, terminated, truncated, info
