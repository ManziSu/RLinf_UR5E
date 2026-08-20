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
"""Double-tap 'r' home-reset handshake in the start/end keyboard wrappers.

Unlike the 'x' early-exit flag, ``home_reset_requested`` must NOT latch: the
runner performs one reset per double-tap, so the flag is cleared as soon as it
has been published on ``info``.
"""

import time

import gymnasium as gym
import numpy as np
import pytest

from rlinf.envs.realworld.common.wrappers import (
    keyboard_start_end_with_port_selection as port_mod,
)
from rlinf.envs.realworld.common.wrappers import keyboard_start_end_wrapper as base_mod
from rlinf.envs.realworld.common.wrappers import (
    spacemouse_with_keyboard_start_end as sm_mod,
)


class _StubListener:
    """Stands in for the evdev-backed listener; tests push keys directly."""

    def __init__(self):
        self.queued: list[str] = []

    def pop_pressed_keys(self) -> list[str]:
        pressed, self.queued = self.queued, []
        return pressed


class _StubExpert:
    """Idle SpaceMouse: no deflection, no buttons, so the policy action passes."""

    def get_action(self):
        return np.zeros(6), np.zeros(2, dtype=bool)


class _StubConfig:
    action_mode = "delta_pose"
    rotation_frame = "tool"
    pose_action_scale = np.ones(6) * 0.01


class _StubEnv(gym.Env):
    config = _StubConfig()

    def reset(self, **kwargs):
        return {}, {}

    def step(self, action):
        return {}, 0.0, False, False, {}


def _make(module, cls_name, monkeypatch, **kwargs):
    monkeypatch.setattr(module, "KeyboardListener", _StubListener)
    if hasattr(module, "SpaceMouseExpert"):
        monkeypatch.setattr(module, "SpaceMouseExpert", _StubExpert)
    return getattr(module, cls_name)(_StubEnv(), **kwargs)


WRAPPERS = [
    (base_mod, "KeyboardStartEndWrapper", {}),
    (
        port_mod,
        "KeyboardStartEndWithPortSelection",
        {"enable_port_selection": True},
    ),
    (
        sm_mod,
        "SpacemouseWithKeyboardStartEnd",
        {"enable_port_selection": True},
    ),
]


def _press(wrapper, *keys):
    wrapper.listener.queued = list(keys)
    return wrapper.step(np.zeros(7, dtype=np.float32))[4]


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_single_r_only_arms_the_request(module, cls_name, kwargs, monkeypatch):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    info = _press(env, "r")
    assert info["keyboard_event"] == "home_reset_request"
    assert info["home_reset_requested"] is False


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_second_r_confirms_once_and_does_not_latch(
    module, cls_name, kwargs, monkeypatch
):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    _press(env, "r")
    info = _press(env, "r")
    assert info["keyboard_event"] == "home_reset_confirmed"
    assert info["home_reset_requested"] is True
    # One-shot: the runner must not reset again on the following steps.
    assert _press(env)["home_reset_requested"] is False


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_other_key_cancels_the_request(module, cls_name, kwargs, monkeypatch):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    _press(env, "r")
    _press(env, "v")
    info = _press(env, "r")
    # Back to arming, not confirming.
    assert info["keyboard_event"] == "home_reset_request"
    assert info["home_reset_requested"] is False


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_window_expiry_rearms_instead_of_confirming(
    module, cls_name, kwargs, monkeypatch
):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    env.HOME_RESET_CONFIRM_WINDOW_S = 0.05
    _press(env, "r")
    time.sleep(0.1)
    info = _press(env, "r")
    assert info["keyboard_event"] == "home_reset_request"
    assert info["home_reset_requested"] is False


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_r_and_x_handshakes_are_independent(module, cls_name, kwargs, monkeypatch):
    """'x' and 'r' each ``continue`` before the cancel block, so an armed 'r'
    survives an 'x' press (and vice versa). Only the *other* keys cancel."""
    env = _make(module, cls_name, monkeypatch, **kwargs)
    _press(env, "r")
    info = _press(env, "x")
    assert info["keyboard_event"] == "exit_request"
    assert info["home_reset_requested"] is False
    # The home-reset arming is still live, so this 'r' confirms.
    info = _press(env, "r")
    assert info["keyboard_event"] == "home_reset_confirmed"
    assert info["home_reset_requested"] is True
    # ...and the exit handshake is likewise still armed, unconfirmed.
    assert info["exit_requested"] is False
    assert _press(env, "x")["exit_requested"] is True


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_recording_keys_still_work(module, cls_name, kwargs, monkeypatch):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    info = _press(env, "v")
    if kwargs.get("enable_port_selection"):
        # 'v' opens the port menu; a digit is what actually starts the episode.
        assert info["keyboard_phase"] == "pre"
        info = _press(env, "2")
    assert info["keyboard_event"] == "start"
    assert info["keyboard_phase"] == "rec"
    assert info["home_reset_requested"] is False
