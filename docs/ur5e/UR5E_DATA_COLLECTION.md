# UR5e Data Collection Quick Guide

## Overview

The UR5e data collection pipeline includes three critical fixes for training-ready data:

1. **Rot6d encoding** - Removes ±π sign ambiguity in wrist orientation
2. **Gripper forward-fill** - Converts stateful dead zone to explicit commands
3. **Idle frame trimming** - Removes bracketing frames before/after intervention

These fixes are **automatically applied** during collection. No manual post-processing needed.

## Quick Start

### Collect data
```bash
python examples/embodiment/collect_ur5e_data.py \
    --robot-ip 192.168.1.100 \
    --output-dir ./datasets/my_task \
    --num-episodes 50
```

### Verify fixes are active
```bash
python scripts/verify_ur5e_fixes.py ./datasets/my_task/rank_0/id_0
```

Expected output:
```
Rot6d conversion          ✓ State is 22-D (rot6d encoding active)
Gripper forward-fill      ✓ All 98 gripper commands are ±1.0 (forward-fill active)
Idle boundary trim        ✓ Episode starts and ends with motion (trim active)

✓ All fixes are active.
```

## What Gets Fixed

### Before fixes
```python
# State rotvec can flip sign between frames (same pose, opposite axis)
t=37: state[10:13] = [ 1.976, -2.442,  0.008]  ← rotvec
t=38: state[10:13] = [-1.976,  2.442, -0.009]  ← equivalent but flipped

# Gripper has stateful dead zone (0.0 means "keep previous")
t=10: action[6] = 1.0   # open
t=11: action[6] = 0.0   # dead zone → still open
t=20: action[6] = -1.0  # close
t=21: action[6] = 0.0   # dead zone → still closed

# Episodes include idle frames from before/after human takes control
frames 0-5:    intervene_flag=False, all-zero actions (not demonstration)
frames 6-103:  intervene_flag=True, real human input
frames 104-108: intervene_flag=False, all-zero actions (not demonstration)
```

### After fixes
```python
# State orientation is rot6d (6-D, no sign ambiguity)
t=37: state[10:16] = [0.234, -0.972, 0.001, -0.845, -0.535, 0.028]  ← rot6d
t=38: state[10:16] = [0.234, -0.972, 0.001, -0.845, -0.535, 0.028]  ← same

# Gripper is explicit binary (±1.0 only)
t=10: action[6] = 1.0   # open
t=11: action[6] = 1.0   # explicitly keep open
t=20: action[6] = -1.0  # close
t=21: action[6] = -1.0  # explicitly keep closed

# Episodes are trimmed to intervention span
frames 0-97:  intervene_flag=True, real human input (was frames 6-103)
```

## Technical Details

See [ur5e_data_fixes.md](ur5e_data_fixes.md) for:
- Detailed problem descriptions and root causes
- Implementation locations in the codebase
- Integration flow (collection → training)
- Unit test coverage

## Troubleshooting

### Verification script fails

**"State is 19-D (rotvec pass-through)"**
- The `UR5eStateRot6d` transform was skipped
- Check that `UR5eDataConfigFactory.create()` includes it in `data_transforms`
- File: [rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py:175](../rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py#L175)

**"Found N dead-zone gripper commands"**
- Forward-fill was not applied during collection
- Check that `CollectEpisode._clean_ur5e_episode()` calls `forward_fill_gripper()`
- File: [rlinf/envs/wrappers/collect_episode.py:634](../rlinf/envs/wrappers/collect_episode.py#L634)

**"Episode starts/ends with idle frames"**
- Boundary trimming was not applied
- Check that `CollectEpisode._clean_ur5e_episode()` calls `trim_idle_boundary()`
- File: [rlinf/envs/wrappers/collect_episode.py:627](../rlinf/envs/wrappers/collect_episode.py#L627)

### Unit tests fail

Run individual test groups:
```bash
pytest tests/unit_tests/test_ur5e_data_cleaning.py::TestGripperForwardFill -v
pytest tests/unit_tests/test_ur5e_data_cleaning.py::TestTrimIdleBoundary -v
pytest tests/unit_tests/test_ur5e_data_cleaning.py::TestRotvecToRot6d -v
```

**Note:** Rot6d tests require the `openpi` package. Skip if testing in a minimal environment:
```bash
pytest tests/unit_tests/test_ur5e_data_cleaning.py -v -k "not Rotvec"
```

## Memory Notes

The user has encountered these issues before:

- [SpaceMouse hidraw permissions](../.claude/projects/-home-pksun-UR-programs-RLinf/memory/ur5e-spacemouse-hidraw-permissions.md) - Device access troubleshooting
- [UR5e gripper action deadzone](../.claude/projects/-home-pksun-UR-programs-RLinf/memory/ur5e-gripper-action-deadzone.md) - 第7维 ±0.5 对称死区的记录

These fixes address the gripper deadzone issue systematically in the data pipeline.
