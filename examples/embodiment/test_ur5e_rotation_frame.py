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

"""Rotation-composition contract for the UR5e TCP increment paths (no hardware).

Checks that the shared ``compose_rotation`` helper is a real rotation
composition (not axis-angle addition), that ``"tool"`` and ``"base"`` pick the
frame they claim, and that the env's ``_integrate_delta_pose`` and the teleop
wrappers all route through it with the env's configured frame.
"""

import sys
import types

import numpy as np
from scipy.spatial.transform import Rotation as R

from rlinf.envs.realworld.common.pose_utils import (
    DEFAULT_ROTATION_FRAME,
    compose_rotation,
    validate_rotation_frame,
)


def _install_fake_spacemouse():
    fake_sm = types.ModuleType("pyspacemouse")

    class _FakeDevice:
        def read(self):
            class _S:
                x = y = z = roll = pitch = yaw = 0.0
                buttons = [0, 0]

            return _S()

    fake_sm.open = lambda device_index=0: _FakeDevice()
    sys.modules.setdefault("pyspacemouse", fake_sm)


def check_frames():
    """tool == right-multiply, base == left-multiply, and they differ."""
    cur = np.array([np.pi, 0.0, 0.0])  # TCP pointing down, the UR5e reset pose
    delta = np.array([0.0, 0.1, 0.0])  # 0.1 rad about y

    tool = compose_rotation(cur, delta, "tool")
    base = compose_rotation(cur, delta, "base")

    expected_tool = (R.from_rotvec(cur) * R.from_rotvec(delta)).as_rotvec()
    expected_base = (R.from_rotvec(delta) * R.from_rotvec(cur)).as_rotvec()
    assert np.allclose(tool, expected_tool), f"tool frame wrong: {tool}"
    assert np.allclose(base, expected_base), f"base frame wrong: {base}"

    # At a non-identity current orientation the two conventions must diverge,
    # otherwise this test could not tell them apart.
    assert not np.allclose(tool, base), (
        "tool and base must differ at pi rotation; test would be vacuous"
    )
    print("[ok] compose_rotation: tool=right-multiply, base=left-multiply, distinct")

    assert DEFAULT_ROTATION_FRAME == "tool", (
        "default must stay 'tool' to match the reference teleop script"
    )
    try:
        validate_rotation_frame("wrist")
    except ValueError:
        print("[ok] validate_rotation_frame rejects unknown frames; default is 'tool'")
    else:
        raise AssertionError("validate_rotation_frame accepted an unknown frame")


def check_not_addition():
    """Composition must differ from naive rotvec addition, and stay a rotation."""
    cur = np.array([np.pi, 0.0, 0.0])
    delta = np.array([0.0, 0.1, 0.0])

    composed = compose_rotation(cur, delta, "tool")
    naive = cur + delta
    assert not np.allclose(composed, naive, atol=1e-3), (
        "composition collapsed to addition; the bug this guards is back"
    )

    # A rotvec's norm is its angle: adding orthogonal increments to a pi
    # rotation inflates it past pi, which is how the old code drifted.
    assert np.linalg.norm(composed) <= np.pi + 1e-9, (
        f"composed angle {np.linalg.norm(composed)} exceeds pi"
    )
    assert np.linalg.norm(naive) > np.pi, "expected naive addition to overshoot pi"
    print("[ok] composition != rotvec addition, and stays within angle pi")


def check_repeated_small_deltas():
    """50 tool-frame steps of 0.02 rad == one 1.0 rad turn about the tool axis."""
    cur = np.array([np.pi, 0.0, 0.0])
    step = np.array([0.0, 0.0, 0.02])  # rot_scale default, about tool z

    acc = cur.copy()
    for _ in range(50):
        acc = compose_rotation(acc, step, "tool")

    one_shot = compose_rotation(cur, np.array([0.0, 0.0, 1.0]), "tool")
    assert np.allclose(
        R.from_rotvec(acc).as_matrix(), R.from_rotvec(one_shot).as_matrix(), atol=1e-9
    ), "repeated tool-frame steps must accumulate to the single equivalent turn"
    print("[ok] 50 x 0.02 rad tool-frame steps == one 1.0 rad turn")


def check_env_integrate_uses_frame():
    """UR5eRobotConfig.rotation_frame drives _integrate_delta_pose."""
    from rlinf.envs.realworld.ur5e.ur5e_env import UR5eRobotConfig

    try:
        UR5eRobotConfig(robot_ip="0.0.0.0", rotation_frame="wrist")
    except ValueError:
        print("[ok] UR5eRobotConfig rejects an unknown rotation_frame")
    else:
        raise AssertionError("UR5eRobotConfig accepted rotation_frame='wrist'")

    cfg = UR5eRobotConfig(robot_ip="0.0.0.0")
    assert cfg.rotation_frame == "tool", "env default frame must be 'tool'"

    # Drive _integrate_delta_pose without constructing the env (which would open
    # hardware): it only touches self.config and self._state.
    from rlinf.envs.realworld.ur5e.ur5e_env import UR5eEnv

    class _FakeState:
        tcp_pose = np.array([0.3, 0.0, 0.3, np.pi, 0.0, 0.0])

    shim = types.SimpleNamespace(config=cfg, _state=_FakeState())
    delta = np.array([0.001, 0.0, 0.0, 0.0, 0.02, 0.0])
    got = UR5eEnv._integrate_delta_pose(shim, delta)

    want_rot = compose_rotation(_FakeState.tcp_pose[3:], delta[3:6], "tool")
    assert np.allclose(got[3:6], want_rot), (
        f"env must compose in the configured frame: {got[3:6]} != {want_rot}"
    )
    assert np.isclose(got[0], 0.301), f"position must still add in base frame: {got[0]}"

    # Same call with base frame must land somewhere else, proving the field is
    # actually read rather than defaulted.
    cfg_base = UR5eRobotConfig(robot_ip="0.0.0.0", rotation_frame="base")
    shim_base = types.SimpleNamespace(config=cfg_base, _state=_FakeState())
    got_base = UR5eEnv._integrate_delta_pose(shim_base, delta)
    assert not np.allclose(got[3:6], got_base[3:6]), (
        "rotation_frame='base' produced the same target as 'tool'"
    )
    print("[ok] env _integrate_delta_pose honours config.rotation_frame")


def check_safety_box_forwarded():
    """The env must hand the TCP safety box to the controller.

    The box used to be clamped only on the absolute-target path, so in the
    default incremental mode it silently did nothing.
    """
    import inspect

    from rlinf.envs.realworld.ur5e.ur5e_controller import UR5eController
    from rlinf.envs.realworld.ur5e.ur5e_env import UR5eEnv

    launch_params = inspect.signature(UR5eController.launch_controller).parameters
    for name in ("ee_pose_limit_min", "ee_pose_limit_max", "rotation_frame"):
        assert name in launch_params, f"launch_controller missing {name}"

    src = inspect.getsource(UR5eEnv._setup_hardware)
    for name in ("ee_pose_limit_min=", "ee_pose_limit_max=", "rotation_frame="):
        assert name in src, f"env does not forward {name} to the controller"
    print("[ok] env forwards the safety box and rotation frame to the controller")


def check_wrappers_use_env_frame():
    """All three teleop wrappers read the env's frame and compose, not add."""
    _install_fake_spacemouse()

    import gymnasium as gym

    from rlinf.envs.realworld.common.wrappers.ur5e_spacemouse_intervention import (
        UR5eSpacemouseIntervention,
    )

    class _FakeState:
        def __init__(self):
            self.joint_positions = np.zeros(6)
            self.tcp_pose = np.array([0.3, 0.0, 0.3, np.pi, 0.0, 0.0])

    class _FakeCfg:
        def __init__(self, rotation_frame):
            self.is_dummy = False
            self.action_mode = "joint"
            self.rotation_frame = rotation_frame
            self.pose_action_scale = np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02])

    class _FakeEnv(gym.Env):
        def __init__(self, rotation_frame):
            self.config = _FakeCfg(rotation_frame)
            self._state = _FakeState()
            self._controller = object()
            self.action_space = gym.spaces.Box(
                low=-6.28, high=6.28, shape=(7,), dtype=np.float32
            )
            self.observation_space = gym.spaces.Dict({})

        def reset(self, **kwargs):
            return {}, {}

        def step(self, action):
            return {}, 0.0, False, False, {}

    tcp = np.array([0.3, 0.0, 0.3, np.pi, 0.0, 0.0])
    ang = np.array([0.0, 1.0, 0.0])
    lin = np.zeros(3)

    for frame in ("tool", "base"):
        w = UR5eSpacemouseIntervention(_FakeEnv(frame), gripper_enabled=True)
        assert w.rotation_frame == frame, "wrapper ignored config.rotation_frame"
        got = w._integrate_pose(tcp, lin, ang)
        want = compose_rotation(tcp[3:], ang * w.rot_scale, frame)
        assert np.allclose(got[3:6], want), f"{frame}: {got[3:6]} != {want}"

    # An unknown frame in the env config must fail loudly at wrap time, not
    # silently fall back to a different feel.
    try:
        UR5eSpacemouseIntervention(_FakeEnv("wrist"), gripper_enabled=True)
    except ValueError:
        pass
    else:
        raise AssertionError("wrapper accepted rotation_frame='wrist'")
    print("[ok] UR5eSpacemouseIntervention composes in the env's frame")

    # The other two wrappers open keyboard listeners on construction, so check
    # their source routes through the shared helper instead of instantiating.
    import inspect

    from rlinf.envs.realworld.common.wrappers import (
        keyboard_tcp_intervention,
        spacemouse_with_keyboard_start_end,
    )

    for mod in (keyboard_tcp_intervention, spacemouse_with_keyboard_start_end):
        src = inspect.getsource(mod)
        name = mod.__name__.rsplit(".", 1)[-1]
        assert "compose_rotation(" in src, f"{name} does not use compose_rotation"
        assert "self.rotation_frame" in src, f"{name} does not read rotation_frame"
        assert "as_rotvec()" not in src, f"{name} still hand-rolls rotation math"
        # The shadowing bug: a helper named after the attribute it fetches makes
        # get_wrapper_attr return the bound method instead of the controller.
        assert "def _controller(self)" not in src, f"{name} still shadows _controller"
        assert "def _current_state(self)" not in src, f"{name} still shadows _state"
    print("[ok] keyboard/start-end wrappers route through the shared helper")


def check_safety_box_still_clamps():
    """The env-side clamp survives the rotation refactor."""
    from rlinf.envs.realworld.ur5e.ur5e_env import UR5eEnv, UR5eRobotConfig

    cfg = UR5eRobotConfig(
        robot_ip="0.0.0.0",
        ee_pose_limit_min=[0.15, -0.40, 0.02],
        ee_pose_limit_max=[0.70, 0.40, 0.60],
    )

    class _FakeState:
        tcp_pose = np.array([0.699, 0.0, 0.3, np.pi, 0.0, 0.0])

    shim = types.SimpleNamespace(config=cfg, _state=_FakeState())
    got = UR5eEnv._integrate_delta_pose(shim, np.array([0.05, 0.0, 0.0, 0, 0, 0]))
    assert np.isclose(got[0], 0.70), f"x must clamp to the box max, got {got[0]}"
    print("[ok] env safety box still clamps the integrated target")


def check_wrapper_defaults_when_field_absent():
    """A config predating ``rotation_frame`` must fall back to the shared default."""
    _install_fake_spacemouse()

    import gymnasium as gym

    from rlinf.envs.realworld.common.wrappers.ur5e_spacemouse_intervention import (
        UR5eSpacemouseIntervention,
    )

    class _Cfg:
        is_dummy = False
        action_mode = "joint"
        pose_action_scale = np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02])

        def __init__(self, frame):
            self.rotation_frame = frame

    class _Env(gym.Env):
        def __init__(self, frame):
            self.config = _Cfg(frame)
            self._state = types.SimpleNamespace(
                tcp_pose=np.array([0.3, 0.0, 0.3, np.pi, 0.0, 0.0]),
                joint_positions=np.zeros(6),
            )
            self._controller = None
            self.action_space = gym.spaces.Box(-6.28, 6.28, (7,), np.float32)
            self.observation_space = gym.spaces.Dict({})

        def reset(self, **kwargs):
            return {}, {}

        def step(self, action):
            return {}, 0.0, False, False, {}

    class _OldCfg:
        is_dummy = False
        action_mode = "joint"
        pose_action_scale = np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02])

    old_env = _Env("tool")
    old_env.config = _OldCfg()
    assert UR5eSpacemouseIntervention(old_env).rotation_frame == DEFAULT_ROTATION_FRAME
    print("[ok] wrapper falls back to the default frame on an older config")


def main():
    print("=" * 64)
    print("UR5e rotation-composition contract check (offline, no hardware)")
    print("=" * 64)
    check_frames()
    check_not_addition()
    check_repeated_small_deltas()
    check_env_integrate_uses_frame()
    check_safety_box_forwarded()
    check_safety_box_still_clamps()
    check_wrappers_use_env_frame()
    check_wrapper_defaults_when_field_absent()
    print("\nAll UR5e rotation-composition checks passed.")


if __name__ == "__main__":
    main()
