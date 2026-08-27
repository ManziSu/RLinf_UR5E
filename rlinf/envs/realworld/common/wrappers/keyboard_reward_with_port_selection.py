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
import numpy as np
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

    Early exit:
        ``x``     pressed twice within :attr:`EXIT_CONFIRM_WINDOW_S` confirms;
                  any other key cancels. On confirmation the action gate closes
                  so the arm is held immediately, and ``exit_requested`` goes
                  out on ``info``. The runner then homes the robot, writes a
                  checkpoint and stops.

    Action gate (``require_port_before_action``, on by default):
        Until a port is picked the policy action is replaced by an all-zero
        hold, so the arm stays put. Without it the arm starts moving on the
        first step after ``reset``: ``step`` executes the action *before*
        reading the keyboard, and the frozen pi0.5 reference is already driving
        under whatever :attr:`DEFAULT_TASK_DESCRIPTION` names. With the board
        loaded at any other port that means driving confidently at the wrong
        hole -- the ``ee_pose_limit`` box stops it leaving the workspace but not
        reaching for the wrong target.

        The zero action is a true hold, not a no-op: ``delta_pose`` scales it to
        a zero TCP increment, and ``0.0`` sits inside the gripper's symmetric
        ``binary_gripper_threshold`` dead zone, so the gripper keeps its state.

        Only the *policy* action is gated. ``UR5eSpacemouseIntervention`` sits
        inside this wrapper and overrides the action after the gate, so manual
        SpaceMouse jogging still works -- the operator can position the arm
        before choosing a port.

    Rewards replace the env's geometric reward every step (``always_replace``);
    with no keypress the step scores ``0.0``.
    """

    PEDAL_DEBOUNCE_S = 0.2

    # Same handshake window as KeyboardStartEndWrapper, so the muscle memory
    # carries over from data collection.
    EXIT_CONFIRM_WINDOW_S = 5.0

    # Must stay identical to SpacemouseWithKeyboardStartEnd /
    # KeyboardStartEndWithPortSelection / KeyboardRLTPolicySwitchWrapper.
    PORT_OPTIONS = [1, 2, 3, 4]
    PORT_TASK_TEMPLATES = {
        1: "pull out the peg from the port to the left of port 2",
        2: "pull out peg from port 2",
        3: "pull out peg from port 3",
        4: "pull out the peg from the port to the right of port 3",
    }
    DEFAULT_TASK_DESCRIPTION = "pull out peg from port 2"

    ACTOR_GATE_KEY = "b"
    REWARD_KEYS = {"j": -1.0, "k": 0.0, "l": 1.0}
    TERMINATING_REWARD_KEYS = frozenset({"j", "l"})
    EXIT_KEY = "x"

    def __init__(
        self,
        env: gym.Env,
        enable_port_selection: bool = False,
        reward_mode: str = "always_replace",
        require_port_before_action: bool = True,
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

        # Hold the arm until a port is picked. Only meaningful with port
        # selection enabled: without it no key can ever satisfy the gate, so it
        # would stall the episode forever.
        self._require_port_before_action = bool(
            require_port_before_action and enable_port_selection
        )
        # Logged once per episode so the operator learns why nothing is moving
        # without the message repeating at 10 Hz.
        self._hold_notice_logged = False

        # False until the operator presses 'b': the frozen reference policy drives
        # the arm and RealworldRLTRoute records no transitions.
        self._rlt_switch_flags = False
        self._last_press_ts: dict[str, float] = {}

        # Double-tap 'x' early exit. Latched once confirmed: the runner needs to
        # still see the flag on later steps while it winds the run down.
        self._exit_armed_ts = -math.inf
        self._exit_confirmed = False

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
        # Re-arm both gates every episode. _selected_port used to survive reset,
        # but then the arm was released the moment an episode flipped and the
        # operator got no terminal signal that a new one had begun -- the 'b'
        # latch had silently cleared, so a missed press meant a whole episode
        # driven by the frozen reference and not one transition recorded.
        # Holding the arm until a port is re-picked makes the boundary explicit.
        self._selected_port = None
        # _current_task_description deliberately keeps last episode's value: the
        # arm is held and nothing is recorded until a port is picked, so it
        # drives nothing, and keeping it avoids flashing the port-2 default.
        # The episode banner below already says ARM HELD, so suppress the
        # first-step hold notice: it used to restate the banner one line later,
        # which read like two separate events.
        self._hold_notice_logged = True
        self.listener.pop_pressed_keys()
        obs, info = self.env.reset(seed=seed, options=options)
        self._publish_infos(info)
        # Printed after _publish_infos so the banner reflects the cleared gates.
        self._print_episode_banner()
        return obs, info

    @property
    def action_gate_open(self) -> bool:
        """True when the policy action is allowed through to the robot."""
        # A confirmed exit holds the arm immediately rather than waiting for the
        # runner to wind down. Only the *policy* action is gated, so the operator
        # can still jog the tool clear with the SpaceMouse on the way out.
        if self._exit_confirmed:
            return False
        return not self._require_port_before_action or self._selected_port is not None

    def _hold_action(self, action: ActType) -> ActType:
        """Return an all-zero action shaped like ``action`` (a physical hold)."""
        if isinstance(action, np.ndarray):
            return np.zeros_like(action, dtype=action.dtype)
        return np.zeros_like(np.asarray(action, dtype=np.float64))

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        # Gate BEFORE stepping: the inner env executes the action immediately,
        # so checking afterwards would let one reference-policy action through.
        gate_open = self.action_gate_open
        if not gate_open:
            action = self._hold_action(action)
            if not self._hold_notice_logged:
                self._hold_notice_logged = True
                self._log(
                    "Holding the arm: no port selected yet. Press 1-4 to pick a "
                    "port ('v' prints the key map), then 'b' to hand control to "
                    "the Stage2 actor."
                )

        obs, reward, terminated, truncated, info = self.env.step(action)

        keyboard_reward, keyboard_terminated, event = self._consume_keys()
        if self.reward_mode == "always_replace":
            reward = keyboard_reward
        terminated = terminated or keyboard_terminated

        self._publish_infos(info)
        info["keyboard_reward"] = keyboard_reward
        info["rlt_policy_switch_event"] = event
        info["action_gate_open"] = gate_open
        return obs, reward, terminated, truncated, info

    def _publish_infos(self, info: dict[str, Any]) -> None:
        """Write the infos RealworldRLTRoute and the prompt path consume."""
        info["rlt_switch_flags"] = self._rlt_switch_flags
        # Key name matches the collection wrappers so the runner-side check is
        # the same one collect_real_data.py already uses.
        info["exit_requested"] = self._exit_confirmed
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

            # 'x' skips the pedal debounce on purpose: a deliberate double-tap
            # can land inside PEDAL_DEBOUNCE_S, and the listener already
            # collapses autorepeat, so one press is one event here.
            if key == self.EXIT_KEY:
                if self._exit_confirmed:
                    continue
                if now - self._exit_armed_ts <= self.EXIT_CONFIRM_WINDOW_S:
                    self._exit_confirmed = True
                    event = "exit_confirmed"
                    self._log(
                        "Early exit confirmed. Arm is held now; the run stops "
                        "after the current step finishes (up to ~1 min), then "
                        "homes the arm and saves a checkpoint. Do not Ctrl-C."
                    )
                else:
                    self._exit_armed_ts = now
                    event = "exit_request"
                    self._log(
                        f"Press 'x' again within {self.EXIT_CONFIRM_WINDOW_S:.0f} s "
                        "to confirm early exit; any other key cancels."
                    )
                continue

            # Any other key cancels a pending, unconfirmed exit request.
            if self._exit_armed_ts != -math.inf and not self._exit_confirmed:
                self._exit_armed_ts = -math.inf
                self._log("Early-exit request cancelled.")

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
                    self._log(
                        f"Reward {reward:+.1f} scored (port {self._selected_port})."
                    )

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

    def _episode_banner_lines(self) -> list[str]:
        """The short per-episode prompt: state, then the one key it wants next."""
        if self._exit_confirmed:
            # An episode can still flip after the exit is confirmed. Prompting
            # for a port here contradicted the confirmation one line earlier and
            # made it look like the exit had been dropped.
            return [
                "--- SHUTTING DOWN | arm held ---",
                "    waiting for the current step to finish, then homing and "
                "saving a checkpoint",
            ]
        if self._require_port_before_action and self._selected_port is None:
            state = "ARM HELD"
            todo = "press 1-4 to pick a port, then 'b' to hand over to the actor"
        elif not self._rlt_switch_flags:
            port = (
                f"port {self._selected_port}"
                if self._selected_port is not None
                else "no port"
            )
            state = f"REFERENCE DRIVING ({port})"
            todo = "press 'b' to hand over to the actor"
        else:
            state = f"ACTOR DRIVING (port {self._selected_port})"
            todo = "press j / l to end the episode"
        return [
            f"--- new episode | {state} ---",
            f"    {todo}",
            "    'v' full key map | 'x' twice to exit",
        ]

    def _print_episode_banner(self) -> None:
        """Announce a new episode through the same log stream as every other event.

        This used to be a full boxed key map written straight to stdout. Ray
        forwards worker stdout unprefixed and untimestamped, so the box landed
        between timestamped INFO lines with no ordering cue and dwarfed the one
        line that mattered. Routing it through _log keeps the episode boundary
        in sequence with the port/'b'/reward events around it.
        """
        for line in self._episode_banner_lines():
            self._log(line)

    def _print_key_map(self) -> None:
        """The full reference map, on demand via 'v'."""
        lines = [
            "=" * 62,
            "RLT Stage-2 keyboard map",
            "=" * 62,
        ]
        if self._require_port_before_action:
            if self._selected_port is None:
                lines.append("  ARM HELD -- press 1-4 to pick a port and release it")
            else:
                lines.append(f"  arm released (port {self._selected_port} selected)")
            lines.append("-" * 62)
        lines += [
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
        lines += [
            "  v            print this map",
            f"  x x          safe exit within {self.EXIT_CONFIRM_WINDOW_S:.0f} s "
            "(homes arm, saves checkpoint)",
            "=" * 62,
        ]
        # One _log call, not one per line: the map is a single block and
        # interleaving it line-by-line with 10 Hz step events would shred it.
        self._log("full key map\n" + "\n".join(lines))

    def _log(self, message: str) -> None:
        logger = getattr(getattr(self.env, "unwrapped", self.env), "_logger", None)
        if logger is not None:
            logger.info(message)
        else:
            print(f"[KeyboardRewardWithPortSelection] {message}")
