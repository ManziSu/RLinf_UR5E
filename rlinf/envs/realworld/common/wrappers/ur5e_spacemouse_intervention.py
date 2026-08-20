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

"""SpaceMouse teleoperation for the UR5e, in both env action modes.

The wrapper adapts the SpaceMouse's raw 6-D Cartesian velocity to whatever the
wrapped env's ``config.action_mode`` expects:

* ``"delta_pose"`` (default) — the env itself integrates TCP increments and
  solves IK, so this wrapper only converts the deflection into the env's
  normalized ``[dx, dy, dz, drx, dry, drz, gripper]`` units by dividing the
  requested physical motion (``pos_scale`` metres / ``rot_scale`` radians per
  unit deflection) by the env's ``pose_action_scale``, then clipping to
  [-1, 1]. ``pos_scale`` / ``rot_scale`` therefore keep the same physical
  meaning they had in joint mode, so existing YAML gains carry over unchanged.
* ``"joint"`` — the env takes absolute joint targets, so this wrapper does the
  Cartesian integration itself: it reads the current TCP pose, applies the
  scaled increment, solves IK on the controller seeded at the current joints,
  and returns ``[q1..q6, gripper]``. The rotation increment is composed in the
  frame ``config.rotation_frame`` names (see
  ``rlinf/envs/realworld/common/pose_utils.py``), the same convention the
  controller applies on the ``delta_pose`` path, so the teleop feel does not
  change with the action mode.

Rotation axes can be locked with ``rotation_axes`` (default ``"z"``: yaw only).
The mask is applied to the raw deflection, so a locked axis contributes nothing
in either action mode and does not count as operator input. Translation is
always free.

When the SpaceMouse is idle the wrapped policy action passes through unchanged,
exactly like the base wrapper, and the intervention is surfaced on
``info["intervene_action"]`` / ``info["intervene_flag"]`` for BC targets.
"""

import time

import gymnasium as gym
import numpy as np

from rlinf.envs.realworld.common.pose_utils import (
    DEFAULT_ROTATION_FRAME,
    build_rotation_axis_mask,
    compose_rotation,
    validate_rotation_frame,
)
from rlinf.envs.realworld.common.spacemouse.spacemouse_expert import SpaceMouseExpert


def _sample_gripper_action(is_open: bool) -> float:
    """Binary gripper command in UR5e action convention (+1 open, -1 closed).

    ``UR5eEnv.step`` applies a symmetric dead zone: only ``|cmd| >=
    binary_gripper_threshold`` (default 0.5) commands a state, anything in
    between holds the current one. A 0.0 "closed" command would therefore land
    in the dead zone and never actuate the gripper.
    """
    return 1.0 if is_open else -1.0


class UR5eSpacemouseIntervention(gym.Wrapper):
    """SpaceMouse teleoperation wrapper for the UR5e env.

    Args:
        env: The (unwrapped or lightly wrapped) UR5e env exposing ``config``,
            ``_state`` (with ``tcp_pose`` and ``joint_positions``) and — in
            ``"joint"`` mode — ``_controller`` with a ``compute_ik`` method.
        pos_scale: Metres of TCP translation per unit SpaceMouse deflection per
            step. Tuned small for fine peg-insertion teleop.
        rot_scale: Radians of TCP rotation per unit SpaceMouse deflection per step.
        gripper_enabled: Whether the SpaceMouse buttons drive the gripper.
        rotation_axes: Which rotation axes the SpaceMouse may drive, in the
            frame ``config.rotation_frame`` names. Defaults to ``"z"`` — yaw
            only, with roll and pitch locked — because tilting the puck is easy
            to do by accident during fine insertion teleop. Pass ``"xyz"`` for
            full 6-DOF, or see
            ``rlinf.envs.realworld.common.pose_utils.build_rotation_axis_mask``
            for the accepted forms. Translation is never masked.
        intervene_hold_s: Seconds to keep routing SpaceMouse control after the
            last nonzero input, matching the base wrapper's latch behaviour.
    """

    def __init__(
        self,
        env: gym.Env,
        pos_scale: float = 0.01,
        rot_scale: float = 0.02,
        gripper_enabled: bool = True,
        rotation_axes: str = "z",
        intervene_hold_s: float = 0.5,
    ):
        super().__init__(env)
        self.expert = SpaceMouseExpert()
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.gripper_enabled = gripper_enabled
        self.rotation_axes = rotation_axes
        self._rot_mask = build_rotation_axis_mask(rotation_axes)
        self.intervene_hold_s = intervene_hold_s

        config = env.get_wrapper_attr("config")
        self.action_mode = getattr(config, "action_mode", "delta_pose")
        # Follow the env's convention rather than hardcoding one: joint mode
        # composes the rotation here, delta_pose mode composes it downstream in
        # the controller, and the two must agree or teleop feel flips with the
        # action mode.
        self.rotation_frame = validate_rotation_frame(
            getattr(config, "rotation_frame", DEFAULT_ROTATION_FRAME)
        )
        # Physical teleop step / env normalization step -> action units. Guard
        # against a zero scale so a misconfigured axis cannot divide by zero.
        env_scale = np.asarray(
            getattr(config, "pose_action_scale", np.ones(6)), dtype=np.float64
        )
        self._env_pose_scale = np.where(np.abs(env_scale) < 1e-12, 1.0, env_scale)

        self.last_intervene = 0.0
        self.left, self.right = False, False
        self.gripper_action = _sample_gripper_action(is_open=True)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_intervene = 0.0
        self.left, self.right = False, False
        self.gripper_action = _sample_gripper_action(is_open=True)
        return obs, info

    # These helpers must not be named after the attributes they fetch:
    # ``get_wrapper_attr`` checks this object's ``__dir__()`` first, so a method
    # named ``_controller`` would shadow the env's ``_controller`` and hand back
    # the bound method instead of the controller.
    def _get_state(self):
        """Fetch the latest robot state from the wrapped env."""
        return self.get_wrapper_attr("_state")

    def _get_controller(self):
        return self.get_wrapper_attr("_controller")

    def _integrate_pose(
        self, tcp_pose: np.ndarray, lin_vel: np.ndarray, ang_vel: np.ndarray
    ) -> np.ndarray:
        """Apply a Cartesian delta to a TCP pose [x,y,z, rx,ry,rz] (axis-angle).

        Translation is added in the base frame; the rotation increment is
        composed in the frame the env's ``rotation_frame`` names, so joint mode
        feels the same as the ``delta_pose`` path the controller drives.
        """
        target = np.array(tcp_pose, dtype=np.float64)
        target[:3] = target[:3] + lin_vel * self.pos_scale

        target[3:6] = compose_rotation(
            target[3:6], ang_vel * self.rot_scale, self.rotation_frame
        )
        return target

    def _teleop_action(self, policy_action: np.ndarray):
        """Return (action, replaced) — the IK-mapped SpaceMouse action or the
        policy action if the SpaceMouse is idle."""
        expert_a, buttons = self.expert.get_action()
        self.left, self.right = bool(buttons[0]), bool(buttons[1])

        lin_vel = np.asarray(expert_a[:3], dtype=np.float64)
        # Zero the locked rotation axes before the idle check, so twisting a
        # locked axis does not latch an intervention that commands no motion.
        ang_vel = np.asarray(expert_a[3:6], dtype=np.float64) * self._rot_mask

        moving = np.linalg.norm(np.concatenate([lin_vel, ang_vel])) > 0.001
        if moving or self.left or self.right:
            self.last_intervene = time.time()

        if self.gripper_enabled:
            if self.left:  # close
                self.gripper_action = _sample_gripper_action(is_open=False)
            elif self.right:  # open
                self.gripper_action = _sample_gripper_action(is_open=True)

        if time.time() - self.last_intervene >= self.intervene_hold_s:
            return policy_action, False

        if self.action_mode == "delta_pose":
            # The env integrates the increment and solves IK; convert the
            # requested physical motion into the env's normalized units.
            delta = np.concatenate(
                [lin_vel * self.pos_scale, ang_vel * self.rot_scale]
            )
            normalized = np.clip(delta / self._env_pose_scale, -1.0, 1.0)
            action = np.concatenate(
                [
                    normalized.astype(np.float32),
                    [np.float32(self.gripper_action)],
                ]
            )
            return action, True

        # Joint mode: integrate and solve IK here, since the env takes absolute
        # joint targets.
        state = self._get_state()
        tcp_pose = np.asarray(state.tcp_pose, dtype=np.float64)
        q_cur = np.asarray(state.joint_positions, dtype=np.float64)

        target_pose = self._integrate_pose(tcp_pose, lin_vel, ang_vel)

        q_target = self._get_controller().compute_ik(target_pose, q_cur).wait()[0]
        if q_target is None:
            # Unreachable pose — hold the current joints rather than jump.
            q_target = q_cur

        action = np.concatenate(
            [np.asarray(q_target, dtype=np.float32), [np.float32(self.gripper_action)]]
        )
        return action, True

    def step(self, action):
        new_action, replaced = self._teleop_action(np.asarray(action))
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["intervene_flag"] = replaced
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info
