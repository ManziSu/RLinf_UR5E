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

"""Episode-level cleaning for teleop-collected UR5e delta-pose data.

Two defects in the raw recording cannot be repaired by a per-sample dataset
transform, because both need the whole episode in view:

1. The gripper channel is *stateful*. The env treats ``|cmd| < threshold`` as
   "hold whatever the gripper is doing" (see ``UR5eRobotEnv.step``), so a
   recorded ``0.0`` means different physical things at different times. A
   behaviour-cloning policy sees identical targets for "stay open" and "stay
   closed" and cannot resolve them from the image alone.
   :func:`forward_fill_gripper` rewrites the channel into an explicit
   open/close command at every frame.

2. The teleop collect loop steps the env with a placeholder zero action before
   the operator takes over and after they let go, so each episode is bracketed
   by frames that command no motion while the scene looks mid-task. Training on
   them teaches the policy to idle at exactly the moments it should start and
   finish. :func:`trim_idle_boundary` drops those bracketing frames.

Both helpers are pure functions over a list of per-frame dicts — the format
``LeRobotDatasetWriter.add_episode`` consumes — so they can run inline during
collection or offline over an already-written dataset.

Note that state-channel noise is *not* handled here. Anything applied only at
collection time changes the recorded distribution without changing what the
robot reports at inference, which is a train/serve mismatch that surfaces only
on hardware. Those channels are dropped inside the dataset transform chain
instead — see
:class:`~rlinf.models.embodiment.openpi.dataconfig.ur5e_dataconfig.UR5eStateSelect`.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "GRIPPER_ACTION_INDEX",
    "UR5E_STATE_GRIPPER_INDEX",
    "forward_fill_gripper",
    "trim_idle_boundary",
    "clean_ur5e_episode",
]

#: Index of the gripper command inside the 7-D UR5e action
#: ``[dx, dy, dz, drx, dry, drz, gripper]``.
GRIPPER_ACTION_INDEX = 6

#: Index of ``gripper_position`` inside the 19-D UR5e state vector. The state is
#: an alphabetically-sorted concat of the ``_get_obs`` keys
#: (gripper_position, tcp_force, tcp_pose, tcp_velocity), so the normalized
#: opening lands first.
UR5E_STATE_GRIPPER_INDEX = 0


def _frame_action(frame: dict[str, Any]) -> np.ndarray:
    return np.asarray(frame["actions"], dtype=np.float32).reshape(-1)


def _flag(frame: dict[str, Any], key: str) -> bool:
    """Read a per-frame bool flag stored as a shape-(1,) array."""
    value = frame.get(key)
    if value is None:
        return False
    return bool(np.asarray(value).any())


def forward_fill_gripper(
    steps: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.5,
    initial_open: Optional[bool] = None,
    state_gripper_index: int = UR5E_STATE_GRIPPER_INDEX,
) -> list[dict[str, Any]]:
    """Rewrite the gripper channel so every frame carries an explicit command.

    The env's dead zone means a recorded value in ``(-threshold, +threshold)``
    commands nothing and the gripper holds its previous state. This replaces
    each such value with the last *effective* command, so the channel becomes a
    function of the visible scene rather than of the command history. Frames
    before any explicit command inherit the gripper state measured at the start
    of the episode.

    The output uses ``+1.0`` for open and ``-1.0`` for close — the same
    convention the env decodes — so replaying a cleaned episode reproduces the
    original gripper motion exactly.

    Args:
        steps: Per-frame dicts, each with an ``"actions"`` array whose
            ``state_gripper_index``-th entry is the gripper command. Not
            mutated; frames are shallow-copied.
        threshold: Dead-zone half-width, matching
            ``UR5eRobotConfig.binary_gripper_threshold``.
        initial_open: Gripper state at episode start, used to seed leading
            dead-zone frames. When ``None``, it is read from the first frame's
            ``"state"`` vector (normalized opening, 0 = closed, 1 = open).
            Falls back to open when no state is available.
        state_gripper_index: Index of the normalized gripper opening within the
            state vector.

    Returns:
        A new list of frames with a fully-determined gripper channel.

    Raises:
        ValueError: If *threshold* is not positive, which would make the dead
            zone meaningless and silently change the decoded gripper states.
    """
    if threshold <= 0.0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    if not steps:
        return []

    if initial_open is None:
        first_state = steps[0].get("state")
        if first_state is None:
            initial_open = True
        else:
            state = np.asarray(first_state, dtype=np.float32).reshape(-1)
            # The recorded opening is normalized to [0, 1]; treat the midpoint
            # as the open/closed split, consistent with the controller's own
            # ``gripper_state = 1 if position > 0.5``.
            initial_open = bool(state[state_gripper_index] > 0.5)

    held = 1.0 if initial_open else -1.0

    cleaned: list[dict[str, Any]] = []
    for frame in steps:
        action = _frame_action(frame)
        cmd = float(action[GRIPPER_ACTION_INDEX])
        if cmd >= threshold:
            held = 1.0
        elif cmd <= -threshold:
            held = -1.0
        # else: dead zone, keep the previous effective command.

        action = action.copy()
        action[GRIPPER_ACTION_INDEX] = held
        new_frame = dict(frame)
        new_frame["actions"] = action
        cleaned.append(new_frame)

    return cleaned


def trim_idle_boundary(
    steps: Sequence[dict[str, Any]],
    *,
    require_intervene: bool = True,
    motion_eps: float = 1e-6,
) -> list[dict[str, Any]]:
    """Drop leading and trailing frames that command no end-effector motion.

    Only the two contiguous runs at the episode boundaries are removed. Zero
    actions *inside* the episode are left alone: those are the operator
    deliberately holding still (settling before an insertion, waiting for the
    gripper to close), which is behaviour worth learning.

    A boundary frame is idle when its six pose increments are all within
    *motion_eps* of zero and — when *require_intervene* is set and the flag was
    recorded — the frame is not marked as human intervention. The flag is the
    more reliable signal, since it distinguishes "the teleop loop had not
    started yet" from "the operator commanded a hold".

    Args:
        steps: Per-frame dicts with ``"actions"`` and optionally
            ``"intervene_flag"``. Not mutated.
        require_intervene: Keep frames whose ``intervene_flag`` is set even if
            their pose increment is zero. Ignored for episodes that carry no
            ``intervene_flag`` at all.
        motion_eps: Magnitude below which a pose increment counts as zero.

    Returns:
        A new list containing the retained frames, in order. Returns an empty
        list when every frame is idle.
    """
    if not steps:
        return []

    has_flag = require_intervene and any("intervene_flag" in f for f in steps)

    def is_idle(frame: dict[str, Any]) -> bool:
        if has_flag and _flag(frame, "intervene_flag"):
            return False
        pose_delta = _frame_action(frame)[:GRIPPER_ACTION_INDEX]
        return bool(np.all(np.abs(pose_delta) <= motion_eps))

    start = 0
    while start < len(steps) and is_idle(steps[start]):
        start += 1

    if start == len(steps):
        return []

    end = len(steps)
    while end > start and is_idle(steps[end - 1]):
        end -= 1

    return [dict(f) for f in steps[start:end]]


def clean_ur5e_episode(
    steps: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.5,
    require_intervene: bool = True,
    motion_eps: float = 1e-6,
) -> list[dict[str, Any]]:
    """Apply both episode-level repairs and restore the terminal ``done`` flag.

    Trimming runs *before* the gripper fill so the fill seeds from the state of
    the first frame that is actually kept. The last surviving frame is marked
    ``done`` (and the others un-marked), since trimming the tail would
    otherwise leave the episode with no terminal frame.

    Note that this deliberately does **not** touch the state channels. Noise-only
    channels are handled by dropping them inside the dataset transform chain
    (``UR5eStateSelect``), which training and inference both run; filtering here
    would only affect recorded data and so would desynchronize the two. See
    :mod:`rlinf.data.postprocess.ur5e_state_denoise`.

    Args:
        steps: Per-frame dicts for one episode. Not mutated.
        threshold: Gripper dead-zone half-width.
        require_intervene: See :func:`trim_idle_boundary`.
        motion_eps: See :func:`trim_idle_boundary`.

    Returns:
        The cleaned episode, or an empty list if nothing survived trimming.
    """
    trimmed = trim_idle_boundary(
        steps, require_intervene=require_intervene, motion_eps=motion_eps
    )
    if not trimmed:
        return []

    cleaned = forward_fill_gripper(trimmed, threshold=threshold)

    for frame in cleaned:
        if "done" in frame:
            frame["done"] = np.array([False], dtype=bool)
    if "done" in cleaned[-1]:
        cleaned[-1]["done"] = np.array([True], dtype=bool)

    return cleaned
