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

"""Shared TCP-pose math for the real-world arms.

Rotation increments must be *composed*, never added on the axis-angle vector:
adding rotvecs rotates about an axis that is neither the current nor the
requested one, and the error grows with the current rotation angle until it
unwinds outright near the 2*pi wrap.

Which side you compose on picks the frame the operator feels, so it is a
convention every call site has to agree on rather than a local detail:

* ``"tool"`` — ``R_new = R_current * R_delta``. The increment is expressed in
  the moving TCP frame, so "rotate about x" means about the current tool x.
* ``"base"`` — ``R_new = R_delta * R_current``. The increment is expressed in
  the fixed robot base frame, so "rotate about x" always means base x.

``build_rotation_axis_mask`` turns a config spec such as ``"z"`` into a 0/1
mask over ``[drx, dry, drz]``, so teleop can free some rotation axes and lock
the rest. The mask applies in the same frame as the increment it gates.
"""

from typing import Union

import numpy as np
from scipy.spatial.transform import Rotation as R

ROTATION_FRAMES = ("tool", "base")

#: Frame used when a config does not say. ``"tool"`` matches the reference
#: teleop script (``Test_UR/test_ur5e_control_servoL.py``), which is the feel
#: the UR5e gains were tuned against.
DEFAULT_ROTATION_FRAME = "tool"

ROTATION_AXES = ("x", "y", "z")


def validate_rotation_frame(frame: str) -> str:
    """Return ``frame`` if it names a supported convention, else raise."""
    if frame not in ROTATION_FRAMES:
        raise ValueError(
            f"rotation frame must be one of {ROTATION_FRAMES}, got {frame!r}."
        )
    return frame


def build_rotation_axis_mask(
    spec: Union[str, list, tuple, np.ndarray, None],
) -> np.ndarray:
    """Return a 3-element 0/1 mask selecting which rotation axes stay live.

    Locking a rotation axis for teleop is a per-axis gate on the increment, so
    it is expressed as a mask multiplied into ``[drx, dry, drz]`` before any
    scaling or composition. The axes are those of the frame the increment is
    expressed in (``rotation_frame``), not always the base frame.

    Args:
        spec: ``None`` or ``"xyz"`` for all axes free; a subset string such as
            ``"z"`` or ``"xz"`` to keep only those axes; ``"none"`` / ``""`` to
            lock all rotation; or a 3-element sequence of truthy values in
            ``[x, y, z]`` order.

    Returns:
        A ``float64`` array of shape (3,) with 1.0 for live axes, 0.0 for
        locked ones.

    Raises:
        ValueError: If ``spec`` names an unknown axis, repeats one, or is a
            sequence of the wrong length. A typo must fail at wrap time rather
            than silently free or lock an axis the operator did not expect.
    """
    if spec is None:
        return np.ones(3, dtype=np.float64)

    if isinstance(spec, str):
        text = spec.strip().lower()
        if text in ("none", ""):
            return np.zeros(3, dtype=np.float64)
        if text == "all":
            return np.ones(3, dtype=np.float64)
        letters = [c for c in text if c not in " ,+"]
        unknown = sorted(set(letters) - set(ROTATION_AXES))
        if unknown:
            raise ValueError(
                f"rotation axes must be drawn from {ROTATION_AXES} (or 'none'/'all'), "
                f"got {spec!r} with unknown {unknown}."
            )
        if len(letters) != len(set(letters)):
            raise ValueError(f"rotation axes repeat an axis: {spec!r}.")
        return np.array([float(a in letters) for a in ROTATION_AXES])

    values = np.asarray(spec, dtype=np.float64).reshape(-1)
    if values.size != 3:
        raise ValueError(
            f"rotation axis mask must have 3 entries [x, y, z], got {spec!r}."
        )
    return (values != 0.0).astype(np.float64)


def compose_rotation(
    current_rotvec: Union[np.ndarray, list],
    delta_rotvec: Union[np.ndarray, list],
    frame: str = DEFAULT_ROTATION_FRAME,
) -> np.ndarray:
    """Compose a rotation increment onto an orientation, both as rotvecs.

    Args:
        current_rotvec: Current orientation ``[rx, ry, rz]`` (axis-angle, rad),
            the convention UR's ``getActualTCPPose`` reports.
        delta_rotvec: Rotation increment ``[drx, dry, drz]`` (axis-angle, rad).
        frame: ``"tool"`` to interpret the increment in the moving TCP frame
            (right-multiply), ``"base"`` in the fixed base frame (left-multiply).

    Returns:
        The composed orientation as a rotvec (3,).
    """
    validate_rotation_frame(frame)
    cur = R.from_rotvec(np.asarray(current_rotvec, dtype=np.float64))
    delta = R.from_rotvec(np.asarray(delta_rotvec, dtype=np.float64))
    composed = cur * delta if frame == "tool" else delta * cur
    return composed.as_rotvec()
