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
"""Per-episode port re-selection and the held-step timeout freeze.

Covers the RLT Stage-2 operator loop: every episode re-arms the port gate and
prints the key map, and steps spent holding the arm do not consume the episode's
``max_episode_steps`` budget.
"""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from omegaconf import OmegaConf

from rlinf.envs.realworld.common.wrappers import (
    keyboard_reward_with_port_selection as rlt_mod,
)
from rlinf.envs.realworld.realworld_env import RealWorldEnv
from rlinf.envs.realworld.venv import NoAutoResetSyncVectorEnv

H = W = 4


class _StubListener:
    def __init__(self):
        self.queued: list[str] = []

    def pop_pressed_keys(self) -> list[str]:
        pressed, self.queued = self.queued, []
        return pressed


class _StubUR5e(gym.Env):
    """Minimal stand-in shaped like the UR5e env RealWorldEnv._wrap_obs expects."""

    task_description = "pull out peg from port 2"

    def __init__(self):
        img = spaces.Box(0, 255, (H, W, 3), np.uint8)
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Dict({"a": spaces.Box(-1, 1, (19,), np.float32)}),
                "frames": spaces.Dict(
                    {"wrist_0": img, "wrist_1": img},
                ),
            }
        )
        self.action_space = spaces.Box(-1, 1, (7,), np.float32)
        self.config = OmegaConf.create({"is_dummy": False})
        self.homed = 0
        self.closed = 0

    def _obs(self):
        return {
            "state": {"a": np.zeros(19, np.float32)},
            "frames": {
                "wrist_0": np.zeros((H, W, 3), np.uint8),
                "wrist_1": np.zeros((H, W, 3), np.uint8),
            },
        }

    def reset(self, *, seed=None, options=None):
        return self._obs(), {}

    def step(self, action):
        return self._obs(), 0.0, False, False, {}

    def go_to_rest(self, joint_reset: bool = False):
        self.homed += 1

    def close(self):
        # Stands in for UR5eEnv.close, which stops the controller and so sends
        # the RTDE servoStop/stopScript/disconnect sequence.
        self.closed += 1


@pytest.fixture
def env(monkeypatch):
    """RealWorldEnv wrapping a stubbed UR5e behind the Stage-2 keyboard wrapper."""
    monkeypatch.setattr(rlt_mod, "KeyboardListener", _StubListener)

    cfg = OmegaConf.create(
        {
            "override_cfg": {},
            "video_cfg": {"save_video": False},
            "seed": 0,
            "use_fixed_reset_state_ids": False,
            "auto_reset": True,
            "ignore_terminations": False,
            "timeout_penalty": -1.0,
            "group_size": 1,
            "main_image_key": "wrist_0",
            "max_episode_steps": 5,
            "init_params": {"id": "stub"},
        }
    )

    def _init_env(self):
        def _make():
            return rlt_mod.KeyboardRewardWithPortSelection(
                _StubUR5e(),
                enable_port_selection=True,
                require_port_before_action=True,
            )

        self.env = NoAutoResetSyncVectorEnv([_make])
        self.task_descriptions = [_StubUR5e.task_description]

    monkeypatch.setattr(RealWorldEnv, "_init_env", _init_env)
    return RealWorldEnv(
        cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )


def _wrapper(env):
    """The keyboard wrapper inside the vector env."""
    return env.env.envs[0]


def _step(env, *keys):
    _wrapper(env).listener.queued = list(keys)
    return env.step(np.zeros((1, 7), np.float32), auto_reset=False)


def test_reset_rearms_the_port_gate(env):
    wrapper = _wrapper(env)
    _step(env, "2")
    assert wrapper.action_gate_open is True

    env.reset()
    # The whole point: a new episode holds the arm again instead of silently
    # carrying the previous episode's port.
    assert wrapper._selected_port is None
    assert wrapper.action_gate_open is False


def test_reset_announces_the_new_episode(env, monkeypatch):
    wrapper = _wrapper(env)
    logged: list[str] = []
    monkeypatch.setattr(wrapper, "_log", logged.append)

    env.reset()

    # A short banner, not the full boxed map: it goes through _log so it stays
    # in sequence with the port/'b'/reward events instead of landing unordered
    # on stdout.
    assert any("new episode" in line for line in logged)
    # Reflects the freshly cleared gates, not the previous episode's state.
    assert any("ARM HELD" in line for line in logged)
    assert any("press 1-4 to pick a port" in line for line in logged)
    # The full map stays behind 'v'.
    assert not any("RLT Stage-2 keyboard map" in line for line in logged)
    assert len(logged) == 3


def test_reset_does_not_restate_the_hold_notice(env, monkeypatch):
    """The banner already says ARM HELD; the step-1 notice would just echo it."""
    env.reset()
    wrapper = _wrapper(env)
    logged: list[str] = []
    monkeypatch.setattr(wrapper, "_log", logged.append)

    _step(env)

    assert not any("Holding the arm" in line for line in logged)


def test_v_logs_the_full_key_map_as_one_block(env, monkeypatch):
    env.reset()
    wrapper = _wrapper(env)
    logged: list[str] = []
    monkeypatch.setattr(wrapper, "_log", logged.append)

    _step(env, "v")

    # One call, so the 10 Hz step events cannot interleave into the box.
    assert len(logged) == 1
    assert "RLT Stage-2 keyboard map" in logged[0]
    assert "x x" in logged[0]


def test_reset_keeps_the_previous_task_description(env):
    wrapper = _wrapper(env)
    _step(env, "3")
    chosen = wrapper.current_task_description
    assert chosen == wrapper.PORT_TASK_TEMPLATES[3]

    env.reset()
    # Held and unrecorded until a port is picked, so keeping the last prompt
    # avoids flashing the port-2 default at the policy.
    assert wrapper.current_task_description == chosen


def test_held_steps_do_not_consume_the_timeout_budget(env):
    env.reset()
    for _ in range(10):  # well past max_episode_steps=5
        _, _, _, truncations, _ = _step(env)
    assert int(env.elapsed_steps[0]) == 0
    assert not bool(truncations.any())


def test_counter_runs_once_a_port_is_picked(env):
    env.reset()
    _step(env)
    assert int(env.elapsed_steps[0]) == 0

    # The gate is sampled before the action executes and the keyboard is read
    # after, so the step that picks the port is itself still held; the gate
    # opens from the next step onward.
    _step(env, "1")
    assert int(env.elapsed_steps[0]) == 0

    for _ in range(3):
        _step(env)
    assert int(env.elapsed_steps[0]) == 3


def test_timeout_still_fires_after_the_gate_opens(env):
    env.reset()
    _step(env, "1")
    truncations = None
    for _ in range(5):  # reaches max_episode_steps=5
        _, _, _, truncations, _ = _step(env)
    assert int(env.elapsed_steps[0]) == 5
    assert bool(truncations.any())


def test_held_steps_report_finite_reward_metric(env):
    env.reset()
    # episode_len is 0 while held; the metric must not go nan.
    _, _, _, _, infos = _step(env)
    assert int(infos["episode"]["episode_len"][0]) == 0
    assert np.isfinite(float(infos["episode"]["reward"][0]))


def test_confirmed_exit_holds_the_arm_and_freezes_the_counter(env):
    env.reset()
    _step(env, "1")
    _step(env)  # gate now open, counter running
    assert int(env.elapsed_steps[0]) == 1

    _step(env, "x")
    _, _, _, _, infos = _step(env, "x")
    assert bool(np.asarray(infos["exit_requested"]).any())
    assert _wrapper(env).action_gate_open is False

    before = int(env.elapsed_steps[0])
    _step(env)
    assert int(env.elapsed_steps[0]) == before


def test_go_home_parks_every_robot(env):
    robot = env.env.envs[0].unwrapped
    assert robot.homed == 0

    assert env.go_home() == 1
    assert robot.homed == 1


def test_go_home_survives_a_failing_robot(env, monkeypatch):
    """A robot that cannot home must not break the shutdown path."""
    robot = env.env.envs[0].unwrapped

    def boom(joint_reset=False):
        raise RuntimeError("controller offline")

    monkeypatch.setattr(robot, "go_to_rest", boom)
    # Reports zero homed rather than propagating.
    assert env.go_home() == 0


def test_go_home_skips_robots_without_go_to_rest(env, monkeypatch):
    robot = env.env.envs[0].unwrapped
    monkeypatch.delattr(type(robot), "go_to_rest")
    assert env.go_home() == 0


def test_close_reaches_the_robot_through_the_wrapper_stack(env):
    """Shutdown must reach UR5eEnv.close, which is what stops the controller.

    Leaving it unclosed strands the RTDE control script on the arm and locks it
    out of the next run, so the cascade through the keyboard wrapper and the
    vector env is the part worth pinning.
    """
    robot = env.env.envs[0].unwrapped
    assert robot.closed == 0

    env.close()

    assert robot.closed == 1
