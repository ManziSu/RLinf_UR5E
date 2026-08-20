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

"""Offline (no-hardware) validation of the UR5e RLT Phase-1 wrapper contract.

This does NOT touch a real robot or SpaceMouse. It builds a fake joint-space env
plus a fake controller/state and drives them through the RLT-relevant wrappers to
assert the real-world RLT contract holds:

* ``KeyboardRLTPolicySwitchWrapper`` injects ``info["rlt_switch_flags"]`` and
  latches True after a 'b' keypress.
* ``UR5eSpacemouseIntervention`` turns a SpaceMouse Cartesian velocity into a
  7-D action and reports it on ``info["intervene_action"]`` /
  ``info["intervene_flag"]`` -- as normalized EE increments under
  ``action_mode="delta_pose"``, or via the controller's ``compute_ik`` as
  ``[q1..q6, gripper]`` under ``action_mode="joint"``.
* ``rotation_axes`` zeroes the locked rotation axes (default: yaw only) without
  touching translation, and a locked-axis-only deflection does not latch an
  intervention.

Run:  python examples/embodiment/test_ur5e_rlt_wrappers.py
"""

import sys
import types

import numpy as np


def _install_fake_hardware_modules():
    """Stub out pyspacemouse and the RLT keyboard listener so imports succeed
    and no physical device is opened."""
    # Fake pyspacemouse: SpaceMouseExpert opens a device in __init__.
    fake_sm = types.ModuleType("pyspacemouse")

    class _FakeDevice:
        def read(self):
            class _S:
                x = y = z = roll = pitch = yaw = 0.0
                buttons = [0, 0]

            return _S()

    fake_sm.open = lambda device_index=0: _FakeDevice()
    sys.modules.setdefault("pyspacemouse", fake_sm)


class FakeState:
    """Mimics UR5eRobotState fields the wrappers read."""

    def __init__(self):
        self.joint_positions = np.zeros(6)
        self.joint_velocities = np.zeros(6)
        self.tcp_pose = np.array([0.3, 0.0, 0.3, np.pi, 0.0, 0.0])
        self.tcp_velocity = np.zeros(6)
        self.gripper_position = 1.0
        self.gripper_state = 1


class _RemoteResult:
    """Mimics the scheduler Worker call handle: ``.wait()`` -> [result]."""

    def __init__(self, value):
        self._value = value

    def wait(self):
        return [self._value]


class FakeController:
    """Mimics UR5eController's remote-call surface used by the wrapper."""

    def __init__(self):
        self.last_ik_pose = None

    def compute_ik(self, target_pose, q_near=None):
        # Return a deterministic pseudo-IK: identity-ish joints derived from pose.
        self.last_ik_pose = np.asarray(target_pose)
        q = np.zeros(6)
        q[:3] = self.last_ik_pose[:3]  # not physical; just observable + finite
        return _RemoteResult(q)


def main():
    _install_fake_hardware_modules()

    import gymnasium as gym

    from rlinf.envs.realworld.common.wrappers.keyboard_rlt_policy_switch_wrapper import (  # noqa: E501
        KeyboardRLTPolicySwitchWrapper,
    )
    from rlinf.envs.realworld.common.wrappers.ur5e_spacemouse_intervention import (
        UR5eSpacemouseIntervention,
    )

    class FakeCfg:
        def __init__(self, action_mode="delta_pose"):
            self.is_dummy = False
            self.action_mode = action_mode
            self.pose_action_scale = np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02])

    class FakeUR5eEnv(gym.Env):
        """Minimal env exposing the attrs the wrappers probe."""

        def __init__(self, action_mode="delta_pose"):
            self.config = FakeCfg(action_mode)
            self._state = FakeState()
            self._controller = FakeController()
            self.action_space = gym.spaces.Box(
                low=-6.28, high=6.28, shape=(7,), dtype=np.float32
            )
            self.observation_space = gym.spaces.Dict({})

        def reset(self, **kwargs):
            return {}, {}

        def step(self, action):
            assert action.shape == (7,), f"bad action shape {action.shape}"
            self._last_action = np.asarray(action)
            return {}, 0.0, False, False, {}

    print("=" * 64)
    print("UR5e RLT Phase-1 wrapper contract check (offline, no hardware)")
    print("=" * 64)

    # ---- KeyboardRLTPolicySwitchWrapper injects rlt_switch_flags ----
    kb_env = KeyboardRLTPolicySwitchWrapper(FakeUR5eEnv())
    kb_env.reset()
    _, _, _, _, info = kb_env.step(np.zeros(7, dtype=np.float32))
    assert "rlt_switch_flags" in info, "rlt_switch_flags missing from info"
    assert info["rlt_switch_flags"] is False, "flag should start False"
    # Simulate a 'b' keypress by flipping the internal latch.
    kb_env._rlt_switch_flags = True
    _, _, _, _, info = kb_env.step(np.zeros(7, dtype=np.float32))
    assert info["rlt_switch_flags"] is True, "flag should latch True"
    print("[ok] KeyboardRLTPolicySwitchWrapper -> info['rlt_switch_flags']")

    import time

    class _MovingExpert:
        def get_action(self):
            return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), [0, 0]

    class _TwistingExpert:
        """All three rotation axes deflected, no translation."""

        def get_action(self):
            return np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), [0, 0]

    policy_action = np.arange(7, dtype=np.float32)

    # ---- UR5eSpacemouseIntervention: idle passthrough (delta_pose) ----
    sm_env = UR5eSpacemouseIntervention(FakeUR5eEnv(), gripper_enabled=True)
    sm_env.reset()
    _, _, _, _, info = sm_env.step(policy_action)
    assert info["intervene_flag"] is False, "idle SpaceMouse must pass through"
    assert "intervene_action" not in info, "no intervene_action when idle"
    print("[ok] UR5eSpacemouseIntervention idle -> policy action passes through")

    # ---- delta_pose mode: active teleop -> normalized increments, no IK ----
    sm_env.last_intervene = time.time()
    sm_env.expert = _MovingExpert()
    _, _, _, _, info = sm_env.step(policy_action)
    assert info["intervene_flag"] is True, "active SpaceMouse must intervene"
    act = info["intervene_action"]
    assert act.shape == (7,), f"intervene action must be 7-D, got {act.shape}"
    # pos_scale 0.01 / pose_action_scale 0.01 == 1.0 on the deflected axis.
    assert np.isclose(act[0], 1.0), f"expected normalized +x of 1.0, got {act[0]}"
    assert np.allclose(act[1:6], 0.0), f"only +x should move, got {act[:6]}"
    assert np.all(np.abs(act[:6]) <= 1.0), "delta action must stay within [-1, 1]"
    # The env, not the wrapper, owns IK in this mode.
    assert sm_env._get_controller().last_ik_pose is None, (
        "delta_pose mode must not call compute_ik in the wrapper"
    )
    print("[ok] delta_pose -> normalized EE increments, wrapper skips IK")

    # ---- joint mode: active teleop -> IK -> absolute joint action ----
    sm_joint = UR5eSpacemouseIntervention(
        FakeUR5eEnv(action_mode="joint"), gripper_enabled=True
    )
    sm_joint.reset()
    sm_joint.last_intervene = time.time()
    sm_joint.expert = _MovingExpert()
    _, _, _, _, info = sm_joint.step(policy_action)
    assert info["intervene_flag"] is True, "active SpaceMouse must intervene"
    act = info["intervene_action"]
    assert act.shape == (7,), f"intervene action must be 7-D, got {act.shape}"
    # The controller saw an IK request whose target advanced +x from 0.3.
    ik_pose = sm_joint._get_controller().last_ik_pose
    assert ik_pose is not None and ik_pose[0] > 0.3, "IK target should move +x"
    print("[ok] joint mode -> IK -> 7-D absolute-joint intervene_action")

    # ---- rotation_axes locks roll/pitch and keeps yaw + all translation ----
    masked = UR5eSpacemouseIntervention(FakeUR5eEnv(), gripper_enabled=True)
    assert masked.rotation_axes == "z", "default should lock roll/pitch"
    masked.reset()
    masked.last_intervene = time.time()
    masked.expert = _TwistingExpert()
    _, _, _, _, info = masked.step(policy_action)
    act = info["intervene_action"]
    assert np.allclose(act[3:5], 0.0), f"roll/pitch must be locked, got {act[3:5]}"
    assert np.isclose(act[5], 1.0), f"yaw must stay live, got {act[5]}"

    # Translation is never masked.
    masked.expert = _MovingExpert()
    masked.last_intervene = time.time()
    _, _, _, _, info = masked.step(policy_action)
    assert np.isclose(info["intervene_action"][0], 1.0), "translation must stay free"

    # A locked-axis-only deflection must not latch an intervention: it would
    # otherwise route a no-op teleop action over the policy for hold_s seconds.
    class _RollOnlyExpert:
        def get_action(self):
            return np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), [0, 0]

    idle_masked = UR5eSpacemouseIntervention(FakeUR5eEnv(), gripper_enabled=True)
    idle_masked.reset()
    idle_masked.expert = _RollOnlyExpert()
    _, _, _, _, info = idle_masked.step(policy_action)
    assert info["intervene_flag"] is False, "locked-axis input must not intervene"

    # Opting back into full 6-DOF still works.
    free = UR5eSpacemouseIntervention(
        FakeUR5eEnv(), gripper_enabled=True, rotation_axes="xyz"
    )
    free.reset()
    free.last_intervene = time.time()
    free.expert = _TwistingExpert()
    _, _, _, _, info = free.step(policy_action)
    assert np.allclose(info["intervene_action"][3:6], 1.0), "xyz must free all axes"

    try:
        UR5eSpacemouseIntervention(FakeUR5eEnv(), rotation_axes="w")
    except ValueError:
        pass
    else:
        raise AssertionError("wrapper accepted rotation_axes='w'")
    print("[ok] rotation_axes masks locked rotation axes, translation untouched")

    print("\nAll UR5e RLT Phase-1 wrapper-contract checks passed.")


if __name__ == "__main__":
    main()
