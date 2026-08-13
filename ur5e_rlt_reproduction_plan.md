# Real-World UR5e RLT Reproduction Plan

**Goal**: Reproduce the RLT (Reinforcement Learning with Tokens) two-stage algorithm on a real UR5e robot, following the Franka real-world RLT pipeline (`examples/embodiment/config/realworld_rlt_stage2_ac_mlp.yaml`) as the authoritative reference.

**Current Status**: `ur5e_env` exists but lacks the wrappers, gripper implementation, and model artifacts needed for RLT. The env itself is fundamentally compatible; the gaps are well-scoped and fixable.

---

## Executive Summary

RLT has two stages:
1. **Stage 1 (SFT)**: Train a VLA (openpi) + RLT token transformer jointly on demonstration data.
2. **Stage 2 (Actor-Critic)**: Freeze the VLA feature extractor and train a lightweight MLP actor/critic using the RLT tokens as state.

The real-world path uses `RealworldRLTRoute`, which is a simple binary mux: when `rlt_switch_flags=False` (default), the VLA's `ref_chunk` executes; when the operator presses `b` (via `KeyboardRLTPolicySwitchWrapper`), `rlt_switch_flags` latches True and the Stage-2 actor takes over. The actor learns from `(z_rl, proprio, ref_chunk)` triples recorded only during the actor phase.

**Three parallel tracks**:
- **Env Track** (ur5e_env side): add wrappers, fix gripper, verify obs contract → **can start immediately**.
- **Data Track**: collect UR5e demos, compute norm stats → **blocked on env track (needs teleop wrapper)**.
- **Model Track**: Stage1 SFT checkpoint, Stage2 config → **blocked on data track (needs norm stats + dataset)**.

---

## Background: The Real-World RLT Contract

### What the algorithm requires (from subagent investigation)

**`RealworldRLTRoute`** (`rlinf/algorithms/rlt/route.py:119-144`):
- Reads `rlt_switch_flags` from env infos (per substep, stacked by `chunk_step`).
- Routes: `routed_actions = torch.where(rlt_switch_flags, actor_actions, ref_chunk)`.
- Sets `forward_inputs["record_transition"] = rlt_switch_flags` → only actor-phase steps train the Stage-2 MLP.

**Env contract** (`rlinf/envs/realworld/realworld_env.py:208-232`):
- Inner gym env returns `{"state": dict[str, np.ndarray], "frames": dict[str, np.ndarray]}`.
- Wrapper produces `{"states": [B, D], "main_images": [B, H, W, 3], "extra_view_images": [B, N-1, H, W, 3], "task_descriptions": list[str]}`.
  - `states` = `np.concatenate([state[k] for k in sorted(state)])` — **sorted-key order**.
  - `main_images` = `frames[main_image_key]` (KeyError if absent).
- Infos must contain:
  - `rlt_switch_flags` (bool per substep, stacked to `[B, chunk_len]` by `chunk_step`).
  - `intervene_action` / `intervene_flag` (for BC targets, optional if no human demos).
  - `success` / `is_success` (for metrics).

**Action shape**: `[B, num_action_chunks, action_dim]` in [-1, 1] (tanh-squashed), sliced per substep.

**Required wrappers** (via `apply_single_arm_wrappers`, `rlinf/envs/realworld/common/wrappers/apply.py:97-155`):
- `KeyboardRLTPolicySwitchWrapper` — **only** source of `rlt_switch_flags` in the real-world stack.
- `SpacemouseIntervention` or `GelloJointIntervention` — produces `intervene_action` / `intervene_flag`.
- `Quat2EulerWrapper` / `RelativeFrame` are Franka-specific (Cartesian control); UR5e (joint control) should **skip** them.

### What UR5e currently has vs. needs

| Component | Current | Gap |
|---|---|---|
| Obs structure | ✅ `{"state": {...}, "frames": {...}}` | None |
| `states` | ✅ 25-D sorted concat | `proprio_dim` must be set to 25 (not 19) |
| `main_images` | ✅ `frames[main_image_key]` | Must have camera connected; `main_image_key: wrist_0` already set |
| `task_description` | ✅ via `UR5eRobotConfig.task_description` | None |
| `rlt_switch_flags` | ❌ **Missing** | Wrapper not applied |
| `intervene_action` | ❌ **Missing** | Wrapper not applied |
| Gripper actuation | ❌ **Stub** (constant 0) | Real implementation needed |
| Action space | ✅ `Box((7,))` absolute joints | Semantics match (though different from Franka EE-delta) |

**Blockers**:
1. `create_ur5e_peg_insertion_env` returns bare env → no wrappers → no `rlt_switch_flags` → RLT degenerates to VLA-only.
2. Gripper stub makes proprio[0] constant and gripper commands inert.
3. No UR5e demo dataset / norm stats / Stage1 checkpoint.

---

## Phase 0: Understand Current State (DONE)

✅ Read RLT doc (`docs/.../rlt.rst`), real-world config (`realworld_rlt_stage2_ac_mlp.yaml`), algorithm code, env_worker, openpi dataconfig.
✅ Confirmed `ur5e_env` obs contract compatibility.
✅ Identified hard blockers (wrapper stack, gripper, data/model artifacts).

---

## Phase 1: Environment Track — Enable RLT Wrappers (CAN START NOW)

**Goal**: Make `UR5ePegInsertionEnv` emit `rlt_switch_flags` and `intervene_action` via wrappers, and fix the gripper stub.

### 1.1. Add UR5e-specific wrapper application

**Why not reuse Franka's `apply_single_arm_wrappers`?**
- Franka applies `RelativeFrame` + `Quat2EulerWrapper` (Cartesian EE control).
- UR5e is joint-space control → those wrappers are semantically wrong.
- Need a UR5e variant applying only teleop + keyboard wrappers.

**Implementation**:
- Create `apply_ur5e_wrappers(env, cfg)` in `rlinf/envs/realworld/common/wrappers/apply.py`.
- Apply (in order):
  1. `SpacemouseIntervention` if `use_spacemouse: True` (provides `intervene_action`).
  2. `KeyboardRLTPolicySwitchWrapper` if `keyboard_reward_wrapper: rlt_policy_switch`.
  3. Skip `RelativeFrame` / `Quat2EulerWrapper` / `GripperCloseEnv`.
- Update `create_ur5e_peg_insertion_env` factory to `return apply_ur5e_wrappers(env, env_cfg)`.

**Files**:
- `rlinf/envs/realworld/common/wrappers/apply.py` (add `apply_ur5e_wrappers`).
- `rlinf/envs/realworld/ur5e/tasks/__init__.py` (update factory).
- `examples/embodiment/config/env/realworld_ur5e_peg_insertion.yaml` (add `keyboard_reward_wrapper: rlt_policy_switch`).

**Verification**:
- `python examples/embodiment/test_ur5e_env.py --robot_ip <ip>` with a spacemouse connected.
- Check `infos` contains `rlt_switch_flags` (False initially, True after pressing `b`), `intervene_action`, `intervene_flag`.

### 1.2. Implement UR5e gripper control

**Current**: `ur5e_controller.py:183-198` only stores `_target_gripper`; digital output code is commented.

**Fix**:
- Uncomment and implement the Robotiq/UR digital I/O or Modbus path (depends on your gripper wiring).
- Update `get_state()` to read actual gripper position (e.g. via input registers for Robotiq 2F-85).
- Set `gripper_position` and `gripper_state` from real hardware, not hardcoded 0.

**Files**:
- `rlinf/envs/realworld/ur5e/ur5e_controller.py` (`set_gripper_command`, `get_state`).
- Reference: `rlinf/envs/realworld/common/gripper/robotiq_gripper.py` (Modbus register map).

**Verification**:
- In test script, send gripper open/close commands and verify `state.gripper_position` changes.
- Confirm proprio[0] is no longer constant 0.

### 1.3. Verify obs keys and camera

- Ensure at least one camera is connected and `main_image_key: wrist_0` maps correctly.
- `is_dummy: False` in the env YAML.
- Check `env.reset()[0]` has `{"states": [25], "main_images": [H, W, 3], "task_descriptions": ["ur5e peg insertion"]}`.

**Outcome**: UR5e env now satisfies the real-world RLT env contract.

---

## Phase 2: Data Track — Collect UR5e Demos & Norm Stats

**Blocked on**: Phase 1 (needs `SpacemouseIntervention` wrapper for teleop).

### 2.1. Collect demonstration data

**Script**: `examples/embodiment/collect_real_data.py` (or the UR5e-specific variant, if any).

**Config**: Copy `examples/embodiment/config/realworld_collect_data_ur5e.yaml` and ensure:
- `env: realworld_ur5e_peg_insertion` (with wrappers applied).
- `use_spacemouse: True`.
- `export_format: "lerobot"`.
- `data_collection.robot_type: "ur5e"`.
- `data_collection.save_path: /path/to/HF_LEROBOT_HOME/data/<ur5e_repo_id>`.

**Collect**:
- 50-200 peg-insertion demos via spacemouse teleop.
- Check that `state` has shape (25,), `actions` has shape (7,), and `wrist_0` image is recorded.

**LeRobot format**: Under `HF_LEROBOT_HOME/`, structure is:
```
data/<ur5e_repo_id>/
  episode_000000.parquet
  ...
meta/<ur5e_repo_id>/
  info.json
  stats.safetensors (created in 2.2)
  videos_chunk_{0..N}/ (if recorded)
```

### 2.2. Compute norm stats

**Script**: `toolkits/lerobot/calculate_norm_stats.py`.

**Run**:
```bash
python toolkits/lerobot/calculate_norm_stats.py \
  --config-name pi05_ur5e_state \
  --repo-id <ur5e_repo_id>
```

This accumulates running stats over `["state", "actions"]` and writes `norm_stats.json` to `config.assets_dirs / data_config.repo_id`.

**If using a new config_name**: Add `pi05_ur5e_state` to `rlinf/models/embodiment/openpi/dataconfig/__init__.py:_CONFIGS` (see Phase 3.1 below). If reusing `pi05_franka_state`, the script will write to its asset dir; you can override later with `openpi_data.norm_stats_path` in Stage1/Stage2 YAMLs.

**Outcome**: `norm_stats.json` with UR5e-specific min/max/mean/std for 25-D state + 7-D action.

---

## Phase 3: Model Track — Stage 1 SFT + Stage 2 Config

**Blocked on**: Phase 2 (needs demo dataset + norm stats).

### 3.1. (Optional) Add UR5e openpi dataconfig

**Why optional?** `LeRobotFrankaEEDataConfig` is dimension-agnostic (no shape assert in `FrankaEEInputs`). You can reuse `pi05_franka_state` and just override `repo_id` / `norm_stats_path` via `openpi_data` in the YAML. Only add a new config if you want a different `action_horizon`, `default_prompt`, or asset structure.

**If adding** (`rlinf/models/embodiment/openpi/dataconfig/__init__.py`):
```python
TrainConfig(
    name="pi05_ur5e_state",
    model=pi0_config.Pi0Config(
        pi05=True, action_horizon=20, discrete_state_input=True
    ),
    data=LeRobotFrankaEEDataConfig(  # Reuse Franka's dimension-agnostic input/output
        repo_id="<ur5e_repo_id>",     # Default; overridable
        base_config=DataConfig(prompt_from_task=True),
        assets=AssetsConfig(
            assets_dir="checkpoints/torch/pi05_ur5e_pretrained/assets"
        ),
        output_action_dim=7,
        pad_state=False,
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "checkpoints/jax/pi05_base"
    ),
    pytorch_weight_path="checkpoints/torch/pi05_base",
    seed=0,
    batch_size=16,
    optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
    ema_decay=0.999,
    num_workers=8,
    num_train_steps=5_000,
    log_interval=5,
    save_interval=250,
),
```

Note: keep the `pi05_` prefix (substring-matched at `openpi_action_model.py:1377` for token length).

### 3.2. Stage 1 SFT config

**Copy**: `examples/sft/config/realworld_rlt_stage1_sft_openpi_pi05.yaml` → `realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml`.

**Changes**:
```yaml
runner:
  experiment_name: "realworld_rlt_stage1_sft_openpi_pi05_ur5e"

data:
  train_data_paths: "/path/to/HF_LEROBOT_HOME"  # Contains data/ and meta/

actor:
  model:
    model_path: "/path/to/pi05_base_checkpoint"  # Or pi05_franka_pretrained if fine-tuning
    num_action_chunks: 20
    num_steps: 4
    openpi:
      config_name: "pi05_ur5e_state"  # Or "pi05_franka_state"
      use_rlt: True
      num_images_in_input: 1  # Or 2 if you have extra_view camera
    openpi_data:
      repo_id: "<ur5e_repo_id>"
      norm_stats_path: "/path/to/norm_stats.json"  # Explicit path
      default_prompt: "insert the peg in the hole"
```

**Launch**:
```bash
bash examples/sft/run_vla_sft.sh realworld_rlt_stage1_sft_openpi_pi05_ur5e
```

**Checkpoint**: Will land at `logs/<run>/checkpoints/global_step_<N>/actor/`. Use this path as `rlt_feature_model.model_path` in Stage 2.

### 3.3. Stage 2 config

**Copy**: `examples/embodiment/config/realworld_rlt_stage2_ac_mlp.yaml` → `realworld_rlt_stage2_ac_mlp_ur5e.yaml`.

**Changes**:
```yaml
defaults:
  - env/realworld_ur5e_peg_insertion@env.train
  - env/realworld_ur5e_peg_insertion@env.eval

cluster:
  num_nodes: 2
  component_placement:
    actor:
      node_group: "gpu"
      placement: 0
    env:
      node_group: ur5e
      placement: 0
    rollout:
      node_group: "gpu"
      placement: 0
  node_groups:
    - label: "gpu"
      node_ranks: 0
    - label: ur5e
      node_ranks: 1
      hardware:
        type: UR5e  # Must match @Hardware.register() in scheduler/hardware/robots/ur5e.py

runner:
  experiment_name: "realworld_rlt_stage2_ac_mlp_ur5e"

rollout:
  rlt_feature_model:
    model_path: "/path/to/logs/<stage1_run>/checkpoints/global_step_<N>/actor"
    openpi:
      config_name: "pi05_ur5e_state"  # Or "pi05_franka_state"
      num_images_in_input: 1
      state_indices: []  # Keep all 25D
    openpi_data:
      repo_id: "<ur5e_repo_id>"
      norm_stats_path: "/path/to/norm_stats.json"

actor:
  model:
    proprio_dim: 25  # UR5e raw state width
    action_dim: 7    # 6 joints + gripper
    num_action_chunks: 10
    ref_num_action_chunks: 20  # Must match Stage1 action_horizon
```

**Launch**:
```bash
bash examples/embodiment/run_embodied_agent.sh realworld_rlt_stage2_ac_mlp_ur5e
```

---

## Phase 4: Integration & Validation

### 4.1. Smoke test the Stage2 config without training

Set `runner.max_steps: 10` and verify:
- Env worker successfully calls `chunk_step`.
- Rollout worker loads Stage1 checkpoint and extracts `rlt_obs` without shape errors.
- `rlt_switch_flags` defaults to False → `ref_chunk` executes.
- Pressing `b` latches `rlt_switch_flags=True` → actor chunk executes.
- `update_rlt_transitions` records `(z_rl, proprio, ref_chunk)` triples only when `rlt_switch_flags=True`.

### 4.2. Run full Stage2 training

- Collect ~300 rollout steps with the VLA `ref_chunk` (warmup).
- Press `b` to switch to the actor.
- Monitor `rlt_loss` (SAC) and success rate.
- After convergence, the actor should match or exceed the VLA `ref_chunk` on the peg-insertion task.

### 4.3. Known dimension edge cases

- If `proprio_dim: 25` causes an upstream OpenPI error, use `openpi.state_indices` to pick a 19-D subset matching the Franka layout (e.g., `[0,13,14,15,16,17,18,19,20,21,22,23,24]` = gripper + tcp_pose + tcp_vel).
- If `num_images_in_input: 1` but you have 2 cameras, the extra view will be fed to OpenPI (may mismatch checkpoint expectations) — either set to 2 or disconnect the second camera.

---

## Risk Mitigation

| Risk | Mitigation |
|---|---|
| Gripper implementation complex | Start with a no-op gripper (fixed open) for initial testing; Stage2 can still train on joint motion. Add gripper control in Phase 1.2 once motion works. |
| Norm stats diverge from Franka | This is expected — UR5e joint ranges differ. As long as Stage1/Stage2 use the **same** norm stats, the pipeline is self-consistent. |
| Stage1 SFT doesn't converge | Verify demo quality (smooth trajectories, consistent success). Check that `rlt_loss` and `vla_loss` both decrease. If VLA loss diverges, reduce `rlt_alpha` from 1.0 to 0.5. |
| `ref_chunk` never hands off to actor | Verify `keyboard_reward_wrapper: rlt_policy_switch` is in the env YAML and `KeyboardRLTPolicySwitchWrapper` is applied. Check logs for "Pedal 'b' pressed". |
| OpenPI checkpoint incompatible | The Stage1 checkpoint must come from a `pi05_*` config with the same `action_horizon` as Stage2 `ref_num_action_chunks`. If missing, you can start Stage1 from the upstream `pi05_base` checkpoint (physical-intelligence/pi0-base-1.0). |

---

## Summary of Deliverables

**Phase 1 (Env)**:
- [ ] `apply_ur5e_wrappers()` in `apply.py`.
- [ ] Updated `create_ur5e_peg_insertion_env` factory.
- [ ] Gripper implementation in `ur5e_controller.py`.
- [ ] Verified `rlt_switch_flags`, `intervene_action` in infos.

**Phase 2 (Data)**:
- [ ] UR5e demo dataset under `HF_LEROBOT_HOME/data/<ur5e_repo_id>/`.
- [ ] `norm_stats.json` computed.

**Phase 3 (Model)**:
- [ ] (Optional) `pi05_ur5e_state` dataconfig entry.
- [ ] `realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml`.
- [ ] Stage1 checkpoint at `logs/.../global_step_<N>/actor/`.
- [ ] `realworld_rlt_stage2_ac_mlp_ur5e.yaml`.

**Phase 4 (Validation)**:
- [ ] Smoke test: VLA `ref_chunk` executes, `b` switches to actor.
- [ ] Full training run: actor converges and matches/exceeds VLA on peg insertion.

---

## Next Steps

1. **Immediate**: Implement Phase 1 (wrappers + gripper). This unblocks data collection.
2. **Then**: Collect demos (Phase 2), compute norm stats.
3. **Finally**: Run Stage1 SFT (Phase 3.2), then Stage2 training (Phase 3.3).

The env-side work (Phase 1) is the critical path and can start now. Once that's done, the rest follows the Franka RLT recipe with config/dimension tweaks.
