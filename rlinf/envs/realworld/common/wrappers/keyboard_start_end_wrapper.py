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


class KeyboardStartEndWrapper(gym.Wrapper):
    """Foot-pedal data-collection wrapper. Pedal binding (``v`` / ``b`` / ``n``):

    * ``v``       — start a rec episode (pre) or abort the current one (rec).
                     Abort drops the buffer; the arm is **not** reset (GELLO
                     keeps tracking the operator).
    * ``b`` (rec) — bump ``segment_id``, debounced at 1 s.
    * ``n`` (rec) — end with reward=1, terminated=True.
    * ``x``       — request an early exit from collection; a second ``x`` within
                    ``EXIT_CONFIRM_WINDOW_S`` confirms it, any other key cancels.
    * ``r``       — request home reset; a second ``r`` within
                    ``HOME_RESET_CONFIRM_WINDOW_S`` confirms and moves arm to home pose.

    Adds ``keyboard_phase`` / ``keyboard_event`` / ``pre_record`` /
    ``record_reset`` / ``segment_advance`` / ``exit_requested`` /
    ``home_reset_requested`` to ``info`` for ``CollectEpisode`` and the
    data-collection runner.
    """

    SEGMENT_DEBOUNCE_S = 1.0
    PEDAL_DEBOUNCE_S = 0.2
    EXIT_CONFIRM_WINDOW_S = 5.0
    HOME_RESET_CONFIRM_WINDOW_S = 3.0

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.listener = KeyboardListener()
        self.logger = get_logger()
        self._recording = False
        self._last_segment_ts = -math.inf
        self._last_press_ts: dict[str, float] = {}
        # Early-exit request state; latches once confirmed so the runner still
        # sees it after the in-flight episode is wrapped up.
        self._exit_armed_ts = -math.inf
        self._exit_confirmed = False
        # Home reset request state; does NOT latch — resets after being consumed.
        self._home_reset_armed_ts = -math.inf
        self._home_reset_confirmed = False

    def reset(self, *, seed=None, options=None):
        self._recording = False
        self._last_segment_ts = -math.inf
        self._last_press_ts.clear()
        # Drain queued presses so they don't leak into the next episode.
        self.listener.pop_pressed_keys()
        return self.env.reset(seed=seed, options=options)

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Pedal owns episode boundaries — pre/abort must NOT auto-reset.
        terminated = False
        truncated = False

        record_reset = False
        segment_advance = False
        event: str | None = None

        for key in self.listener.pop_pressed_keys():
            now = time.monotonic()

            # 'x' skips the pedal debounce on purpose: a deliberate double-tap
            # can land inside PEDAL_DEBOUNCE_S, and the listener already
            # collapses autorepeat, so one press is one event here.
            if key == "x":
                if self._exit_confirmed:
                    continue
                if now - self._exit_armed_ts <= self.EXIT_CONFIRM_WINDOW_S:
                    self._exit_confirmed = True
                    event = "exit_confirmed"
                    self.logger.info(
                        "Early exit confirmed; finishing up and saving data."
                    )
                else:
                    self._exit_armed_ts = now
                    event = "exit_request"
                    self.logger.info(
                        "Press 'x' again within %.0f s to confirm early exit; "
                        "any other key cancels.",
                        self.EXIT_CONFIRM_WINDOW_S,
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
                    self.logger.info(
                        "Home reset confirmed; moving arm to home pose."
                    )
                else:
                    self._home_reset_armed_ts = now
                    event = "home_reset_request"
                    self.logger.info(
                        "Press 'r' again within %.0f s to confirm home reset; "
                        "any other key cancels.",
                        self.HOME_RESET_CONFIRM_WINDOW_S,
                    )
                continue

            # Any other key cancels a pending exit request or home reset request.
            if self._exit_armed_ts != -math.inf and not self._exit_confirmed:
                self._exit_armed_ts = -math.inf
                self.logger.info("Early-exit request cancelled.")
            if self._home_reset_armed_ts != -math.inf and not self._home_reset_confirmed:
                self._home_reset_armed_ts = -math.inf
                self.logger.info("Home reset request cancelled.")

            # Anti-bounce: drop same-key repeats within PEDAL_DEBOUNCE_S
            # (covers operator double-taps and flaky USB key-down bursts).
            if now - self._last_press_ts.get(key, -math.inf) < self.PEDAL_DEBOUNCE_S:
                continue
            self._last_press_ts[key] = now

            if key == "v":
                if self._recording:
                    # Drop the in-progress episode but stay where we are.
                    event = "abort"
                    self._recording = False
                    record_reset = True
                    self._last_segment_ts = -math.inf
                else:
                    # Begin a fresh rec episode at the current pose.
                    event = "start"
                    self._recording = True
                    record_reset = True
                    self._last_segment_ts = -math.inf
            elif key == "b" and self._recording:
                if now - self._last_segment_ts >= self.SEGMENT_DEBOUNCE_S:
                    event = "segment"
                    segment_advance = True
                    self._last_segment_ts = now
                # else: silently ignore — keeps mini-segments out of the data.
            elif key == "n" and self._recording:
                event = "end_success"
                reward = 1.0
                terminated = True
                # Keep _recording=True so this terminating frame keeps
                # pre_record=False — else CollectEpisode skips the
                # reward=1.0 step and only_success drops the episode.
                break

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
