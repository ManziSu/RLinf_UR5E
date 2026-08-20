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

"""Keyboard teleoperation for the UR5e, in both env action modes.

The wrapper adapts keyboard inputs to whatever the wrapped env's
``config.action_mode`` expects:

* ``"delta_pose"`` (default) — the env itself integrates TCP increments and
  solves IK, so this wrapper only converts the key presses into the env's
  normalized ``[dx, dy, dz, drx, dry, drz, gripper]`` units by dividing the
  requested physical motion (``pos_scale`` metres / ``rot_scale`` radians per
  step) by the env's ``pose_action_scale``, then clipping to [-1, 1].
* ``"joint"`` — the env takes absolute joint targets, so this wrapper does the
  Cartesian integration itself: it reads the current TCP pose, applies the
  scaled increment, solves IK on the controller seeded at the current joints,
  and returns ``[q1..q6, gripper]``.

When no keys are pressed or after ``intervene_hold_s``, the wrapped policy
action passes through unchanged, exactly like the base wrapper, and the
intervention is surfaced on ``info["intervene_action"]`` / ``info["intervene_flag"]``
for BC targets.

Key mapping:
  Position: W/S (Y), A/D (X), Q/E (Z)
  Orientation: I/K (Rx), J/L (Ry), U/O (Rz)
  Gripper: G (toggle open/close)
"""

import time

import gymnasium as gym
import numpy as np

from rlinf.envs.realworld.common.keyboard.keyboard_listener import KeyboardListener
from rlinf.envs.realworld.common.pose_utils import (
    DEFAULT_ROTATION_FRAME,
    compose_rotation,
    validate_rotation_frame,
)


class KeyboardTCPIntervention(gym.Wrapper):
    """Keyboard teleoperation wrapper for the UR5e env.

    Args:
        env: The (unwrapped or lightly wrapped) UR5e env exposing ``config``,
            ``_state`` (with ``tcp_pose`` and ``joint_positions``) and — in
            ``"joint"`` mode — ``_controller`` with a ``compute_ik`` method.
        pos_scale: Metres of TCP translation per key press per step.
        rot_scale: Radians of TCP rotation per key press per step.
        intervene_hold_s: Seconds to keep routing keyboard control after the
            last key release, matching the base wrapper's latch behaviour.
    """

    def __init__(
        self,
        env: gym.Env,
        pos_scale: float = 0.005,
        rot_scale: float = 0.01,
        intervene_hold_s: float = 0.5,
    ):
        super().__init__(env)
        self.listener = KeyboardListener()
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.intervene_hold_s = intervene_hold_s

        config = env.get_wrapper_attr("config")
        self.action_mode = getattr(config, "action_mode", "delta_pose")
        # Follow the env's rotation convention rather than hardcoding one, so
        # joint mode (composed here) and delta_pose mode (composed in the
        # controller) feel the same.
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
        # Latched gripper command: +1 open, -1 closed, toggled by G. The env
        # treats |cmd| < binary_gripper_threshold as "hold", so repeating the
        # latch while moving re-asserts the current state without re-actuating.
        self.gripper_action = 1.0

        # Key mapping
        self._key_to_velocity = {
            # Position control (base frame)
            'w': (1, 1.0),   # Y+
            's': (1, -1.0),  # Y-
            'a': (0, -1.0),  # X-
            'd': (0, 1.0),   # X+
            'q': (2, 1.0),   # Z+
            'e': (2, -1.0),  # Z-
            # Orientation control (base frame)
            'i': (3, 1.0),   # Rx+
            'k': (3, -1.0),  # Rx-
            'j': (4, -1.0),  # Ry-
            'l': (4, 1.0),   # Ry+
            'u': (5, 1.0),   # Rz+
            'o': (5, -1.0),  # Rz-
        }

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_intervene = 0.0
        # Reset leaves the gripper open, so start the latch there.
        self.gripper_action = 1.0
        # Drop presses queued while the env was resetting so a stale G tap
        # cannot toggle the gripper on the first step of the new episode.
        self.listener.pop_pressed_keys()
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
        composed in the frame the env's ``rotation_frame`` names, matching the
        controller's ``delta_pose`` path.
        """
        target = np.array(tcp_pose, dtype=np.float64)
        target[:3] = target[:3] + lin_vel * self.pos_scale

        target[3:6] = compose_rotation(
            target[3:6], ang_vel * self.rot_scale, self.rotation_frame
        )
        return target

    def _compute_velocity_from_keys(self, held_keys: set[str]) -> np.ndarray:
        """Compute 6-D velocity vector from currently held keys.

        Returns:
            velocity: [vx, vy, vz, wx, wy, wz] in normalized units
        """
        velocity = np.zeros(6, dtype=np.float64)

        for key in held_keys:
            if key in self._key_to_velocity:
                axis, sign = self._key_to_velocity[key]
                velocity[axis] += sign

        return velocity

    def _teleop_action(self, policy_action: np.ndarray):
        """Return (action, replaced) — the IK-mapped keyboard action or the
        policy action if no keys are held."""
        held_keys = self.listener.get_held_keys()

        # Gripper is edge-triggered: one toggle per physical G keystroke, taken
        # from the listener's press queue (autorepeat already collapsed) rather
        # than from held state, so holding G does not flip it every step and a
        # quick tap between steps is never missed.
        gripper_toggled = False
        for key in self.listener.pop_pressed_keys():
            if key == 'g':
                self.gripper_action = -1.0 if self.gripper_action > 0 else 1.0
                gripper_toggled = True

        # Check if any teleop keys are pressed
        teleop_keys = held_keys & self._key_to_velocity.keys()

        now = time.time()
        if teleop_keys or gripper_toggled:
            self.last_intervene = now

        # A G press must survive the hold-window gate: pop_pressed_keys() has
        # already consumed it, so returning here without emitting the new
        # gripper command would drop the keystroke entirely.
        if not gripper_toggled and now - self.last_intervene >= self.intervene_hold_s:
            return policy_action, False

        # Compute velocity from held keys
        velocity = self._compute_velocity_from_keys(held_keys)

        # If no movement keys, hold pose and only drive the latched gripper.
        if np.linalg.norm(velocity) < 0.001:
            if not gripper_toggled:
                # Nothing to do this step; don't fight the policy for control.
                return policy_action, False
            if self.action_mode == "delta_pose":
                # Zero increment keeps the TCP where it is.
                hold = np.zeros(6, dtype=np.float32)
            else:
                # Joint mode takes absolute targets; repeat the current joints.
                hold = np.asarray(
                    self._get_state().joint_positions, dtype=np.float32
                )
            return (
                np.concatenate([hold, [np.float32(self.gripper_action)]]),
                True,
            )

        lin_vel = velocity[:3]
        ang_vel = velocity[3:6]

        # The latched value rides along with every motion command. Since it
        # mirrors the gripper's real state, repeating it is a no-op for the env's
        # change detection — moving never actuates the gripper, and a G toggle
        # still takes effect on the same step as the motion.
        gripper_value = self.gripper_action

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
                    [np.float32(gripper_value)],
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
            [np.asarray(q_target, dtype=np.float32), [np.float32(gripper_value)]]
        )
        return action, True

    def step(self, action):
        new_action, replaced = self._teleop_action(np.asarray(action))
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["intervene_flag"] = replaced
        return obs, rew, done, truncated, info
