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

import math
import time
from typing import Any, SupportsFloat

import gymnasium as gym
from gymnasium.core import ActType, ObsType

from rlinf.envs.realworld.common.keyboard.keyboard_listener import KeyboardListener
from rlinf.utils.logging import get_logger


class KeyboardStartEndWithPortSelection(gym.Wrapper):
    """Enhanced foot-pedal data-collection wrapper with port selection.

    When 'v' is pressed to start recording, prompts user to select port number (1-4).
    The selected port updates the task_description in observations.

    Key bindings:
    * 'v'       — Start rec (shows port menu) or abort current rec
    * '1-4'     — Select port number (only after pressing 'v' in pre-rec phase)
    * 'b' (rec) — Bump segment_id, debounced at 1 s
    * 'n' (rec) — End with reward=1, terminated=True
    * 'x'       — Request an early exit; press 'x' again within
                  ``EXIT_CONFIRM_WINDOW_S`` to confirm. Any other key, or the
                  window expiring, cancels the request.
    * 'r'       — Request home reset; press 'r' again within
                  ``HOME_RESET_CONFIRM_WINDOW_S`` to confirm and move arm to home pose.

    Adds keyboard_phase/keyboard_event/pre_record/record_reset/segment_advance/
    exit_requested/home_reset_requested to info.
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

    def __init__(self, env: gym.Env, enable_port_selection: bool = True):
        super().__init__(env)
        self.listener = KeyboardListener()
        self._recording = False
        self._waiting_for_port = False
        self._selected_port = None
        self._current_task_description = "pull out peg from port 2"  # Default
        self._last_segment_ts = -math.inf
        self._last_press_ts: dict[str, float] = {}
        self._enable_port_selection = enable_port_selection
        # Early-exit request state: first 'x' arms it, a second 'x' inside the
        # window confirms. Latches once confirmed so the runner still sees the
        # flag on the step after the current episode is wrapped up.
        self._exit_armed_ts = -math.inf
        self._exit_confirmed = False
        # Home reset request state: first 'r' arms it, a second 'r' inside the
        # window confirms. Does NOT latch — resets after being consumed.
        self._home_reset_armed_ts = -math.inf
        self._home_reset_confirmed = False
        self.logger = get_logger()

        # Update observation space to include task_descriptions
        # Note: We don't strictly update observation_space because task_descriptions
        # is metadata (like in RealWorldEnv) and LeRobot handles it separately.
        # The Gymnasium warning about obs not in space is expected and harmless.

    def reset(self, *, seed=None, options=None):
        self._recording = False
        self._waiting_for_port = False
        # Keep selected_port across resets within same collection session
        self._last_segment_ts = -math.inf
        self._last_press_ts.clear()
        self.listener.pop_pressed_keys()

        obs, info = self.env.reset(seed=seed, options=options)

        # Pass dynamic task description through info for RealWorldEnv to use
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description

        return obs, info

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Pedal owns episode boundaries
        terminated = False
        truncated = False

        record_reset = False
        segment_advance = False
        event: str | None = None

        for key in self.listener.pop_pressed_keys():
            now = time.monotonic()

            # 'x' runs ahead of the pedal debounce: a deliberate double-tap can
            # land inside PEDAL_DEBOUNCE_S, and autorepeat is already collapsed
            # by the listener, so one physical press is one event here.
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

            # 'r' for home reset: same double-tap confirmation pattern as 'x'.
            if key == "r":
                if self._home_reset_confirmed:
                    # Already consumed; wait for runner to clear it.
                    continue
                if now - self._home_reset_armed_ts <= self.HOME_RESET_CONFIRM_WINDOW_S:
                    self._home_reset_confirmed = True
                    self._home_reset_armed_ts = -math.inf  # Clear armed state after confirmation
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

            # Any other key cancels pending exit or home reset requests.
            if self._exit_armed_ts != -math.inf and not self._exit_confirmed:
                self._exit_armed_ts = -math.inf
                self.logger.info("↩️  已取消提前退出请求")
            if self._home_reset_armed_ts != -math.inf and not self._home_reset_confirmed:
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

        # Inject task description into observations
        # Note: RealWorldEnv will override obs["task_descriptions"], so we also
        # pass it through info for proper handling
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description

        info["pre_record"] = not self._recording
        info["record_reset"] = record_reset
        info["keyboard_phase"] = "rec" if self._recording else "pre"
        info["keyboard_event"] = event
        info["segment_advance"] = segment_advance
        info["exit_requested"] = self._exit_confirmed
        info["home_reset_requested"] = self._home_reset_confirmed

        # Clear home_reset_confirmed after passing it to info (one-shot flag)
        # Exit flag latches intentionally, but home reset should only trigger once
        if self._home_reset_confirmed:
            self._home_reset_confirmed = False

        return obs, reward, terminated, truncated, info

    def _show_port_menu(self):
        """Display port selection menu in console."""
        self.logger.info("\n" + "="*60)
        self.logger.info("📍 请选择要拔出peg的端口号:")
        self.logger.info("="*60)
        for port in self.PORT_OPTIONS:
            self.logger.info(f"  按 [{port}] - {self.PORT_TASK_TEMPLATES[port]}")
        self.logger.info("="*60 + "\n")

    def _inject_task_description(self, obs: dict) -> dict:
        """Inject or update task_description in observation dict."""
        obs = obs.copy()  # Avoid modifying original
        obs["task_descriptions"] = self._current_task_description
        return obs
