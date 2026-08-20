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
"""Double-tap 'x' early-exit handshake in the start/end keyboard wrappers."""

import time

import gymnasium as gym
import pytest

from rlinf.envs.realworld.common.wrappers import (
    keyboard_start_end_with_port_selection as port_mod,
)
from rlinf.envs.realworld.common.wrappers import keyboard_start_end_wrapper as base_mod


class _StubListener:
    """Stands in for the evdev-backed listener; tests push keys directly."""

    def __init__(self):
        self.queued: list[str] = []

    def pop_pressed_keys(self) -> list[str]:
        pressed, self.queued = self.queued, []
        return pressed


class _StubEnv(gym.Env):
    def reset(self, **kwargs):
        return {}, {}

    def step(self, action):
        return {}, 0.0, False, False, {}


def _make(module, cls_name, monkeypatch, **kwargs):
    monkeypatch.setattr(module, "KeyboardListener", _StubListener)
    return getattr(module, cls_name)(_StubEnv(), **kwargs)


WRAPPERS = [
    (base_mod, "KeyboardStartEndWrapper", {}),
    (
        port_mod,
        "KeyboardStartEndWithPortSelection",
        {"enable_port_selection": True},
    ),
]


def _press(wrapper, *keys):
    wrapper.listener.queued = list(keys)
    return wrapper.step(None)[4]


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_single_x_only_arms_the_request(module, cls_name, kwargs, monkeypatch):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    info = _press(env, "x")
    assert info["keyboard_event"] == "exit_request"
    assert info["exit_requested"] is False


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_second_x_confirms_and_latches(module, cls_name, kwargs, monkeypatch):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    _press(env, "x")
    info = _press(env, "x")
    assert info["keyboard_event"] == "exit_confirmed"
    assert info["exit_requested"] is True
    # Latched: the runner still sees it on later steps while it winds down.
    assert _press(env)["exit_requested"] is True


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_other_key_cancels_the_request(module, cls_name, kwargs, monkeypatch):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    _press(env, "x")
    _press(env, "v")
    info = _press(env, "x")
    # Back to arming, not confirming.
    assert info["keyboard_event"] == "exit_request"
    assert info["exit_requested"] is False


@pytest.mark.parametrize("module,cls_name,kwargs", WRAPPERS)
def test_window_expiry_rearms_instead_of_confirming(
    module, cls_name, kwargs, monkeypatch
):
    env = _make(module, cls_name, monkeypatch, **kwargs)
    env.EXIT_CONFIRM_WINDOW_S = 0.05
    _press(env, "x")
    time.sleep(0.1)
    info = _press(env, "x")
    assert info["keyboard_event"] == "exit_request"
    assert info["exit_requested"] is False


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
    assert info["exit_requested"] is False
