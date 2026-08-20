#!/bin/bash
# Data collection for the UR5e peg task, SpaceMouse teleop + keyboard recording.
#
# Config: examples/embodiment/config/realworld_collect_data_ur5e.yaml
# To go back to keyboard teleop, flip use_spacemouse/use_keyboard there and set
# keyboard_reward_wrapper back to 'start_end' (see docs/ur5e/SPACEMOUSE_SETUP.md).
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

cat <<'BANNER'
======================================================================
UR5e data collection — SpaceMouse teleop
======================================================================
  SpaceMouse   move puck   6-DOF arm control
  SpaceMouse   left btn    close gripper
  SpaceMouse   right btn   open gripper

  keyboard  v    start recording (then pick a port)
  keyboard  1-4  select port
  keyboard  b    bump segment id
  keyboard  n    end recording, mark success
  keyboard  r r  reset arm to home pose (twice within 3 s)
  keyboard  x x  early exit (twice within 5 s), keeps saved episodes
======================================================================
BANNER

python examples/embodiment/collect_real_data.py \
    --config-name realworld_collect_data_ur5e "$@"
