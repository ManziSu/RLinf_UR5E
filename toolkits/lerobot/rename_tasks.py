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

"""Rename tasks in LeRobot dataset metadata files.

This script updates task names in both tasks.jsonl and episodes.jsonl files
to provide more precise spatial descriptions.

Typical usage
-------------
    python toolkits/lerobot/rename_tasks.py \\
        --dataset-dir dataset/RLT \\
        --dry-run

    python toolkits/lerobot/rename_tasks.py \\
        --dataset-dir dataset/RLT
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL file and return list of records."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records to JSONL file."""
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def rename_tasks(
    dataset_dir: str | Path,
    *,
    dry_run: bool = False,
    backup: bool = True,
) -> None:
    """Rename tasks in LeRobot dataset metadata.

    Args:
        dataset_dir: Root directory of the LeRobot dataset containing meta/ subdirectory.
        dry_run: If True, only print what would be changed without writing any files.
        backup: If True, create backup files before modifying.
    """
    dataset_path = Path(dataset_dir)
    meta_dir = dataset_path / "meta"

    if not meta_dir.exists():
        print(f"[ERROR] Meta directory not found: {meta_dir}", file=sys.stderr)
        sys.exit(1)

    tasks_file = meta_dir / "tasks.jsonl"
    episodes_file = meta_dir / "episodes.jsonl"

    if not tasks_file.exists():
        print(f"[ERROR] tasks.jsonl not found: {tasks_file}", file=sys.stderr)
        sys.exit(1)

    if not episodes_file.exists():
        print(f"[ERROR] episodes.jsonl not found: {episodes_file}", file=sys.stderr)
        sys.exit(1)

    # Define task name mapping
    task_mapping = {
        "pull out the peg beside port 2": "pull out the peg from the port to the left of port 2",
        "pull out the peg beside port 3": "pull out the peg from the port to the right of port 3",
    }

    print("[rename] Task name mapping:")
    for old_name, new_name in task_mapping.items():
        print(f"  '{old_name}'")
        print(f"    -> '{new_name}'")
    print()

    # Read tasks.jsonl
    print(f"[rename] Reading {tasks_file}")
    tasks = read_jsonl(tasks_file)

    # Update task names in tasks.jsonl
    tasks_modified = 0
    for task_record in tasks:
        old_task_name = task_record["task"]
        if old_task_name in task_mapping:
            task_record["task"] = task_mapping[old_task_name]
            tasks_modified += 1
            print(f"[rename] Task {task_record['task_index']}: '{old_task_name}' -> '{task_record['task']}'")

    print(f"[rename] Modified {tasks_modified}/{len(tasks)} tasks in tasks.jsonl")
    print()

    # Read episodes.jsonl
    print(f"[rename] Reading {episodes_file}")
    episodes = read_jsonl(episodes_file)

    # Update task names in episodes.jsonl
    episodes_modified = 0
    for ep_record in episodes:
        modified = False
        new_tasks = []
        for task_name in ep_record["tasks"]:
            if task_name in task_mapping:
                new_tasks.append(task_mapping[task_name])
                modified = True
            else:
                new_tasks.append(task_name)

        if modified:
            ep_record["tasks"] = new_tasks
            episodes_modified += 1

    print(f"[rename] Modified {episodes_modified}/{len(episodes)} episodes in episodes.jsonl")
    print()

    if dry_run:
        print("[rename] Dry-run mode — no files written.")
        return

    # Create backups if requested
    if backup:
        tasks_backup = tasks_file.with_suffix(".jsonl.bak")
        episodes_backup = episodes_file.with_suffix(".jsonl.bak")

        print(f"[rename] Creating backup: {tasks_backup}")
        shutil.copy2(tasks_file, tasks_backup)

        print(f"[rename] Creating backup: {episodes_backup}")
        shutil.copy2(episodes_file, episodes_backup)
        print()

    # Write updated files
    print(f"[rename] Writing updated {tasks_file}")
    write_jsonl(tasks_file, tasks)

    print(f"[rename] Writing updated {episodes_file}")
    write_jsonl(episodes_file, episodes)

    print()
    print(f"[rename] Done! Updated {tasks_modified} tasks and {episodes_modified} episodes.")
    if backup:
        print("[rename] Original files backed up with .bak extension.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rename tasks in LeRobot dataset metadata files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--dataset-dir",
        required=True,
        metavar="DIR",
        help="Root directory of the LeRobot dataset (contains meta/ subdirectory).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be changed without writing any files.",
    )
    p.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create backup files before modifying.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    rename_tasks(
        dataset_dir=args.dataset_dir,
        dry_run=args.dry_run,
        backup=not args.no_backup,
    )


if __name__ == "__main__":
    main()
