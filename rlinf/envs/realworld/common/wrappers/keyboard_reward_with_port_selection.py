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

"""Keyboard reward + RLT actor gate + port selection for realworld Stage-2."""

import math
import time
from typing import Any, SupportsFloat

import gymnasium as gym
from gymnasium.core import ActType, ObsType

from rlinf.envs.realworld.common.keyboard.keyboard_listener import KeyboardListener


class KeyboardRewardWithPortSelection(gym.Wrapper):
    """Human reward scoring on top of the RLT critical-phase gate.

    This is :class:`KeyboardRLTPolicySwitchWrapper` plus hand-scored rewards, for
    multi-port peg extraction where a single ``target_ee_pose`` cannot express
    success (four ports, board mounted at an angle).

    Actor gate (unchanged from the policy-switch wrapper):
        ``b``     latch the RLT critical phase -> ``rlt_switch_flags=True``.
                  Until it is pressed the frozen pi0.5 reference drives the arm
                  and nothing is recorded, because the Stage-2 AC MLP head trains
                  from scratch (``actor.model.model_path: null``) and a random
                  head must never command the UR5e. The latch clears on reset.

    Reward keys (only meaningful once the actor is gated on):
        ``j``     ``-1.0``, terminates -- collision, stuck, wrong direction.
        ``k``     ``0.0``            -- in progress, nothing to say yet.
        ``l``     ``+1.0``, terminates -- peg out and TCP retracted.

    ``a``/``c`` are deliberately NOT reward keys: ``KeyboardRewardDoneWrapper``
    uses them, but ``b`` there means "neutral reward" and here means "hand control
    to the actor". Reusing that row would make a slip flip the actor gate, so the
    scoring keys sit on the adjacent ``j``/``k``/``l`` row instead.

    Port selection (identical templates to the collection wrappers, so the same
    key yields the same prompt string in Stage 1 and Stage 2):
        ``1``-``4``  pick the port, publish ``dynamic_task_description``.
        ``v``        print the key map.

    Rewards replace the env's geometric reward every step (``always_replace``);
    with no keypress the step scores ``0.0``.
    """

    PEDAL_DEBOUNCE_S = 0.2

    # Must stay identical to SpacemouseWithKeyboardStartEnd /
    # KeyboardStartEndWithPortSelection / KeyboardRLTPolicySwitchWrapper.
    PORT_OPTIONS = [1, 2, 3, 4]
    PORT_TASK_TEMPLATES = {
        1: "pull out the peg beside port 2",
        2: "pull out peg from port 2",
        3: "pull out peg from port 3",
        4: "pull out the peg beside port 3",
    }
    DEFAULT_TASK_DESCRIPTION = "pull out peg from port 1"

    ACTOR_GATE_KEY = "b"
    REWARD_KEYS = {"j": -1.0, "k": 0.0, "l": 1.0}
    TERMINATING_REWARD_KEYS = frozenset({"j", "l"})

    def __init__(
        self,
        env: gym.Env,
        enable_port_selection: bool = False,
        reward_mode: str = "always_replace",
    ):
        super().__init__(env)
        self.listener = KeyboardListener()
        self.reward_mode = reward_mode
        assert self.reward_mode in ("always_replace",), (
            f"Only 'always_replace' mode is supported, got {reward_mode!r}"
        )

        self._enable_port_selection = enable_port_selection
        self._selected_port: int | None = None
        self._current_task_description = self.DEFAULT_TASK_DESCRIPTION

        # False until the operator presses 'b': the frozen reference policy drives
        # the arm and RealworldRLTRoute records no transitions.
        self._rlt_switch_flags = False
        self._last_press_ts: dict[str, float] = {}

    @property
    def rlt_switch_flags(self) -> bool:
        return self._rlt_switch_flags

    @property
    def current_task_description(self) -> str:
        return self._current_task_description

    def reset(self, *, seed=None, options=None):
        # Drop the latch so every episode starts back on the reference policy.
        self._rlt_switch_flags = False
        self._last_press_ts.clear()
        self.listener.pop_pressed_keys()
        obs, info = self.env.reset(seed=seed, options=options)
        self._publish_infos(info)
        return obs, info

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        keyboard_reward, keyboard_terminated, event = self._consume_keys()
        if self.reward_mode == "always_replace":
            reward = keyboard_reward
        terminated = terminated or keyboard_terminated

        self._publish_infos(info)
        info["keyboard_reward"] = keyboard_reward
        info["rlt_policy_switch_event"] = event
        return obs, reward, terminated, truncated, info

    def _publish_infos(self, info: dict[str, Any]) -> None:
        """Write the infos RealworldRLTRoute and the prompt path consume."""
        info["rlt_switch_flags"] = self._rlt_switch_flags
        if self._enable_port_selection:
            info["dynamic_task_description"] = self._current_task_description
            info["selected_port"] = self._selected_port

    def _consume_keys(self) -> tuple[float, bool, str | None]:
        """Drain the key queue and fold it into (reward, terminated, event).

        Uses ``pop_pressed_keys`` for lossless detection: at 10 Hz control a
        ``get_key`` poll would drop presses, and a dropped ``b`` leaves the
        reference policy driving while the operator believes the actor is live.
        """
        reward = 0.0
        terminated = False
        event: str | None = None

        for key in self.listener.pop_pressed_keys():
            now = time.monotonic()
            if now - self._last_press_ts.get(key, -math.inf) < self.PEDAL_DEBOUNCE_S:
                continue
            self._last_press_ts[key] = now

            if key == self.ACTOR_GATE_KEY:
                if not self._rlt_switch_flags:
                    self._rlt_switch_flags = True
                    event = "enter_actor"
                    self._log("Pedal 'b' pressed; Stage2 actor now drives the arm.")
                else:
                    event = "actor_already_active"

            elif key in self.REWARD_KEYS:
                reward = self.REWARD_KEYS[key]
                if key in self.TERMINATING_REWARD_KEYS:
                    terminated = True
                event = f"reward_{key}"
                if not self._rlt_switch_flags:
                    # Scored while the reference policy was still driving: the
                    # step is not recorded, so say so rather than let the
                    # operator assume it landed in the buffer.
                    self._log(
                        f"Reward {reward:+.1f} scored before 'b'; the reference "
                        "policy is driving and this step is not recorded."
                    )
                else:
                    self._log(f"Reward {reward:+.1f} scored (port {self._selected_port}).")

            elif self._enable_port_selection and key.isdigit():
                port = int(key)
                if port in self.PORT_TASK_TEMPLATES:
                    self._selected_port = port
                    self._current_task_description = self.PORT_TASK_TEMPLATES[port]
                    event = "port_selected"
                    self._log(
                        f"Port {port} selected; task description is now "
                        f"{self._current_task_description!r}."
                    )

            elif key == "v":
                self._print_key_map()

        return reward, terminated, event

    def _print_key_map(self) -> None:
        lines = [
            "",
            "=" * 62,
            "RLT Stage-2 keyboard map",
            "=" * 62,
            f"  b            hand control to the Stage2 actor "
            f"({'active' if self._rlt_switch_flags else 'not yet pressed'})",
            "  j / k / l    reward -1 (fail, ends) / 0 (in progress) / +1 (success, ends)",
        ]
        if self._enable_port_selection:
            for port in self.PORT_OPTIONS:
                marker = "  <- selected" if port == self._selected_port else ""
                lines.append(
                    f"  {port}            {self.PORT_TASK_TEMPLATES[port]}{marker}"
                )
        lines += ["  v            print this map", "=" * 62, ""]
        print("\n".join(lines))

    def _log(self, message: str) -> None:
        logger = getattr(getattr(self.env, "unwrapped", self.env), "_logger", None)
        if logger is not None:
            logger.info(message)
        else:
            print(f"[KeyboardRewardWithPortSelection] {message}")
