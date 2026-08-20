#!/usr/bin/env python3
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

"""Report action-sparsity metrics for a collected LeRobot dataset.

Answers the question teleop-device changes are made to answer: are the recorded
actions continuous enough to train a VLA on, or are they a handful of quantized
levels with long idle stretches?

Usage:
    # One run
    python toolkits/ur5e/analyze_action_quality.py <collect_data run dir or dataset dir>

    # Compare two runs (e.g. keyboard baseline vs SpaceMouse)
    python toolkits/ur5e/analyze_action_quality.py <old run dir> <new run dir>

A "run dir" is anything at or above the LeRobot dataset root, e.g.
    logs/collect_data/20260818-16:42:22
    logs/collect_data/20260818-16:42:22/collected_data/rank_0/id_0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# A dimension with fewer than this many distinct values is effectively a
# discrete switch rather than a continuous control channel.
CONTINUOUS_LEVEL_TARGET = 50
# Fraction of frames with no commanded motion at all; high values mean the
# demonstration is mostly the operator thinking rather than acting.
IDLE_FRAME_BUDGET = 0.20

AXIS_NAMES = ["x", "y", "z", "rx", "ry", "rz"]


def find_episode_files(root: Path) -> list[Path]:
    """Locate episode parquet files at or below ``root``."""
    if root.is_file() and root.suffix == ".parquet":
        return [root]
    files = sorted(root.rglob("episode_*.parquet"))
    return [f for f in files if f.parent.name.startswith("chunk-")]


def load_actions(files: list[Path]) -> tuple[np.ndarray, list[int]]:
    """Stack every episode's actions into one (N, 7) array plus episode lengths."""
    chunks: list[np.ndarray] = []
    lengths: list[int] = []
    for path in files:
        df = pd.read_parquet(path, columns=["actions"])
        arr = np.stack(df["actions"].to_numpy()).astype(np.float64)
        chunks.append(arr)
        lengths.append(len(arr))
    if not chunks:
        raise SystemExit("No episode parquet files found.")
    return np.concatenate(chunks), lengths


def summarize(label: str, root: Path) -> dict:
    files = find_episode_files(root)
    if not files:
        raise SystemExit(f"No episode_*.parquet under {root}")
    actions, lengths = load_actions(files)

    motion = actions[:, :6]
    idle = float((np.abs(motion).sum(axis=1) == 0).mean())
    levels = [int(len(np.unique(motion[:, d]))) for d in range(6)]
    # Mean absolute step-to-step change, over frames where the axis is active.
    # A keyboard produces flat plateaus with occasional jumps; a 6-DOF puck
    # produces a continuously varying signal.
    jerk = []
    for d in range(6):
        diffs = np.abs(np.diff(motion[:, d]))
        jerk.append(float(diffs.mean()) if diffs.size else 0.0)

    print(f"\n{'=' * 68}")
    print(f"{label}")
    print(f"  {root}")
    print(f"{'=' * 68}")
    print(f"episodes: {len(files)}   frames: {len(actions)}   "
          f"mean episode length: {np.mean(lengths):.0f}")
    print()
    print(f"{'axis':<6}{'min':>9}{'max':>9}{'std':>9}{'levels':>9}"
          f"{'mean|Δ|':>10}  verdict")
    for d, name in enumerate(AXIS_NAMES):
        col = motion[:, d]
        ok = levels[d] >= CONTINUOUS_LEVEL_TARGET
        unused = np.allclose(col, 0.0)
        verdict = "unused" if unused else ("continuous" if ok else "quantized")
        print(f"{name:<6}{col.min():>9.3f}{col.max():>9.3f}{col.std():>9.3f}"
              f"{levels[d]:>9d}{jerk[d]:>10.4f}  {verdict}")

    grip = actions[:, 6]
    grip_changes = int((np.diff(np.sign(grip)) != 0).sum())
    print()
    print(f"gripper: values {sorted(set(np.round(np.unique(grip), 3)))[:6]}"
          f"  transitions: {grip_changes}")
    print(f"idle frames (no commanded motion): {idle * 100:.1f}%"
          f"   (target < {IDLE_FRAME_BUDGET * 100:.0f}%)")

    continuous_axes = sum(
        1 for d in range(6)
        if levels[d] >= CONTINUOUS_LEVEL_TARGET and not np.allclose(motion[:, d], 0.0)
    )
    used_axes = sum(1 for d in range(6) if not np.allclose(motion[:, d], 0.0))
    print(f"axes used: {used_axes}/6   of those continuous: {continuous_axes}")

    return {
        "label": label,
        "frames": len(actions),
        "episodes": len(files),
        "idle": idle,
        "levels": levels,
        "used_axes": used_axes,
        "continuous_axes": continuous_axes,
    }


def compare(old: dict, new: dict) -> None:
    print(f"\n{'=' * 68}")
    print("COMPARISON")
    print(f"{'=' * 68}")
    print(f"{'metric':<34}{old['label']:>16}{new['label']:>16}")
    rows = [
        ("idle frames %", f"{old['idle'] * 100:.1f}", f"{new['idle'] * 100:.1f}"),
        ("axes used /6", str(old["used_axes"]), str(new["used_axes"])),
        ("continuous axes /6", str(old["continuous_axes"]), str(new["continuous_axes"])),
        ("median distinct levels/axis",
         f"{int(np.median(old['levels']))}", f"{int(np.median(new['levels']))}"),
        ("frames", str(old["frames"]), str(new["frames"])),
    ]
    for name, a, b in rows:
        print(f"{name:<34}{a:>16}{b:>16}")

    print()
    if new["idle"] < old["idle"] and new["continuous_axes"] > old["continuous_axes"]:
        print("→ Sparsity improved on both axes-continuity and idle-frame count.")
    elif new["continuous_axes"] > old["continuous_axes"]:
        print("→ Action values are more continuous, but idle frames did not drop; "
              "operate with fewer pauses during recording.")
    elif new["idle"] < old["idle"]:
        print("→ Fewer idle frames, but per-axis values are still quantized.")
    else:
        print("→ No measurable improvement in sparsity yet.")


def main(argv: list[str]) -> int:
    if not 1 <= len(argv) <= 2:
        print(__doc__)
        return 2

    if len(argv) == 1:
        summarize("dataset", Path(argv[0]).expanduser().resolve())
        return 0

    old = summarize("baseline", Path(argv[0]).expanduser().resolve())
    new = summarize("new", Path(argv[1]).expanduser().resolve())
    compare(old, new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
