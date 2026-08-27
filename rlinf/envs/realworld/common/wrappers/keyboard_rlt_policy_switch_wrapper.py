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


class KeyboardRLTPolicySwitchWrapper(gym.Wrapper):
    """Press ``b`` to enter the RLT critical phase.

    With ``enable_port_selection``, keys ``1``-``4`` also pick the peg port and
    publish ``dynamic_task_description`` so the Stage-2 prompt distribution
    matches the one recorded during teleop collection. The templates are kept
    identical to the collection wrappers
    (:class:`SpacemouseWithKeyboardStartEnd`,
    :class:`KeyboardStartEndWithPortSelection`) so the same key selects the same
    prompt string in both stages.
    """

    PEDAL_DEBOUNCE_S = 0.2

    # Must stay identical to the collection wrappers' templates.
    PORT_OPTIONS = [1, 2, 3, 4]
    PORT_TASK_TEMPLATES = {
        1: "pull out the peg from the port to the left of port 2",
        2: "pull out peg from port 2",
        3: "pull out peg from port 3",
        4: "pull out the peg from the port to the right of port 3",
    }
    DEFAULT_TASK_DESCRIPTION = "pull out peg from port 2"

    def __init__(self, env: gym.Env, enable_port_selection: bool = False):
        super().__init__(env)
        self.listener = KeyboardListener()
        self._rlt_switch_flags = False
        self._last_press_ts: dict[str, float] = {}
        self._enable_port_selection = enable_port_selection
        self._selected_port: int | None = None
        self._current_task_description = self.DEFAULT_TASK_DESCRIPTION

    @property
    def rlt_switch_flags(self) -> bool:
        return self._rlt_switch_flags

    @property
    def current_task_description(self) -> str:
        return self._current_task_description

    def reset(self, *, seed=None, options=None):
        self._rlt_switch_flags = False
        self._last_press_ts.clear()
        self.listener.pop_pressed_keys()
        obs, info = self.env.reset(seed=seed, options=options)
        # Port choice persists across resets within a session, matching the
        # collection wrappers, so the operator only re-selects when the peg moves.
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description
        return obs, info

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        event: str | None = None
        for key in self.listener.pop_pressed_keys():
            now = time.monotonic()
            if now - self._last_press_ts.get(key, -math.inf) < self.PEDAL_DEBOUNCE_S:
                continue
            self._last_press_ts[key] = now

            if key == "b":
                if not self._rlt_switch_flags:
                    event = "enter_actor"
                    self._rlt_switch_flags = True
                    self._log_info(
                        "Pedal 'b' pressed; switching RLT rollout to Stage2 actor."
                    )
                else:
                    event = "actor_already_active"
            elif self._enable_port_selection and key.isdigit():
                port_num = int(key)
                if port_num in self.PORT_TASK_TEMPLATES:
                    self._selected_port = port_num
                    self._current_task_description = self.PORT_TASK_TEMPLATES[port_num]
                    event = "port_selected"
                    self._log_info(
                        f"Port {port_num} selected; task description is now "
                        f"{self._current_task_description!r}."
                    )

        info["rlt_switch_flags"] = self._rlt_switch_flags
        info["rlt_policy_switch_event"] = event
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description
            info["selected_port"] = self._selected_port
        return obs, reward, terminated, truncated, info

    def _log_info(self, message: str) -> None:
        logger = getattr(self._base_env(), "_logger", None)
        if logger is not None:
            logger.info(message)

    def _base_env(self):
        return getattr(self.env, "unwrapped", self.env)
