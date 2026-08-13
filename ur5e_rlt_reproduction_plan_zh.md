# 真机 UR5e RLT 复现实施计划

**目标**: 在真实 UR5e 机器人上复现 RLT(Reinforcement Learning with Tokens)两阶段算法,参照 Franka 真机 RLT 管线(`examples/embodiment/config/realworld_rlt_stage2_ac_mlp.yaml`)作为权威基准。

**当前状态**: `ur5e_env` 已存在但缺少 RLT 所需的 wrapper、夹爪实现和模型制品。环境本身从根本上兼容;缺口明确且可修复。

---

## 执行摘要

RLT 分两个阶段:
1. **阶段 1 (SFT)**: 在演示数据上联合训练 VLA(openpi)+ RLT token transformer。
2. **阶段 2 (Actor-Critic)**: 冻结 VLA 特征提取器,只训练轻量 MLP actor/critic,使用 RLT token 作为状态。

真机路径使用 `RealworldRLTRoute`,这是一个简单的二路复用器:当 `rlt_switch_flags=False`(默认)时,VLA 的 `ref_chunk`(参考动作序列)执行;当操作员按键盘 `b`(通过 `KeyboardRLTPolicySwitchWrapper`)时,`rlt_switch_flags` 锁存为 True,Stage-2 的 actor 接管。actor 只从 actor 阶段记录的 `(z_rl, proprio, ref_chunk)` 三元组中学习。

**三条并行轨道**:
- **环境轨道**(ur5e_env 侧): 添加 wrapper、修夹爪、验证观测契约 → **现在就能开始**。
- **数据轨道**: 采集 UR5e 演示、计算归一化统计 → **被环境轨道阻塞**(需要遥操作 wrapper)。
- **模型轨道**: Stage1 SFT checkpoint、Stage2 配置 → **被数据轨道阻塞**(需要归一化统计 + 数据集)。

---

## 背景:真机 RLT 契约

### 算法要求(来自子代理调研)

**`RealworldRLTRoute`** (`rlinf/algorithms/rlt/route.py:119-144`):
- 从 env infos 读取 `rlt_switch_flags`(每个 substep 一个,由 `chunk_step` 堆叠)。
- 路由:`routed_actions = torch.where(rlt_switch_flags, actor_actions, ref_chunk)`。
- 设置 `forward_inputs["record_transition"] = rlt_switch_flags` → 只有 actor 阶段的 step 训练 Stage-2 MLP。

**环境契约** (`rlinf/envs/realworld/realworld_env.py:208-232`):
- 内层 gym env 返回 `{"state": dict[str, np.ndarray], "frames": dict[str, np.ndarray]}`。
- Wrapper 产出 `{"states": [B, D], "main_images": [B, H, W, 3], "extra_view_images": [B, N-1, H, W, 3], "task_descriptions": list[str]}`。
  - `states` = `np.concatenate([state[k] for k in sorted(state)])` — **字母序拼接**。
  - `main_images` = `frames[main_image_key]`(缺失则 KeyError)。
- infos 必须包含:
  - `rlt_switch_flags`(bool,每 substep 一个,由 `chunk_step` 堆叠成 `[B, chunk_len]`)。
  - `intervene_action` / `intervene_flag`(用于 BC 目标,如果没有人工演示则可选)。
  - `success` / `is_success`(用于指标)。

**动作形状**: `[B, num_action_chunks, action_dim]`,范围 `[-1, 1]`(tanh 压缩),每 substep 切片。

**必需的 wrapper**(通过 `apply_single_arm_wrappers`,`rlinf/envs/realworld/common/wrappers/apply.py:97-155`):
- `KeyboardRLTPolicySwitchWrapper` — 真机栈中 `rlt_switch_flags` 的**唯一**来源。
- `SpacemouseIntervention` 或 `GelloJointIntervention` — 产生 `intervene_action` / `intervene_flag`。
- `Quat2EulerWrapper` / `RelativeFrame` 是 Franka 专用(笛卡尔控制);UR5e(关节控制)应该**跳过**它们。

### UR5e 当前状态 vs 需求

| 组件 | 当前状态 | 缺口 |
|---|---|---|
| 观测结构 | ✅ `{"state": {...}, "frames": {...}}` | 无 |
| `states` | ✅ 25 维字母序拼接 | `proprio_dim` 必须设为 25(不是 19) |
| `main_images` | ✅ `frames[main_image_key]` | 必须连接相机;`main_image_key: wrist_0` 已设置 |
| `task_description` | ✅ 通过 `UR5eRobotConfig.task_description` | 无 |
| `rlt_switch_flags` | ❌ **缺失** | Wrapper 未应用 |
| `intervene_action` | ❌ **缺失** | Wrapper 未应用 |
| 夹爪驱动 | ❌ **占位符**(常量 0) | 需要真实实现 |
| 动作空间 | ✅ `Box((7,))` 绝对关节位置 | 语义匹配(虽然不同于 Franka EE-delta) |

**阻塞因素**:
1. `create_ur5e_peg_insertion_env` 返回裸环境 → 无 wrapper → 无 `rlt_switch_flags` → RLT 退化为纯 VLA。
2. 夹爪占位符使 proprio[0] 恒定且夹爪指令无效。
3. 无 UR5e 演示数据集 / 归一化统计 / Stage1 checkpoint。

---

## 阶段 0:理解当前状态(已完成)

✅ 阅读 RLT 文档(`docs/.../rlt.rst`)、真机配置(`realworld_rlt_stage2_ac_mlp.yaml`)、算法代码、env_worker、openpi dataconfig。
✅ 确认 `ur5e_env` 观测契约兼容性。
✅ 识别硬性阻塞因素(wrapper 栈、夹爪、数据/模型制品)。

---

## 阶段 1:环境轨道 — 启用 RLT Wrapper(现在就能开始)

**目标**: 让 `UR5ePegInsertionEnv` 通过 wrapper 产出 `rlt_switch_flags` 和 `intervene_action`,并修复夹爪占位符。

### 1.1. 添加 UR5e 专用 wrapper 应用

**为什么不复用 Franka 的 `apply_single_arm_wrappers`?**
- Franka 应用 `RelativeFrame` + `Quat2EulerWrapper`(笛卡尔 EE 控制)。
- UR5e 是关节空间控制 → 那些 wrapper 语义错误。
- 需要一个 UR5e 变体,只应用遥操作 + 键盘 wrapper。

**实现**:
- 在 `rlinf/envs/realworld/common/wrappers/apply.py` 创建 `apply_ur5e_wrappers(env, cfg)`。
- 按顺序应用:
  1. `SpacemouseIntervention` 如果 `use_spacemouse: True`(提供 `intervene_action`)。
  2. `KeyboardRLTPolicySwitchWrapper` 如果 `keyboard_reward_wrapper: rlt_policy_switch`。
  3. 跳过 `RelativeFrame` / `Quat2EulerWrapper` / `GripperCloseEnv`。
- 更新 `create_ur5e_peg_insertion_env` 工厂函数为 `return apply_ur5e_wrappers(env, env_cfg)`。

**文件**:
- `rlinf/envs/realworld/common/wrappers/apply.py`(添加 `apply_ur5e_wrappers`)。
- `rlinf/envs/realworld/ur5e/tasks/__init__.py`(更新工厂函数)。
- `examples/embodiment/config/env/realworld_ur5e_peg_insertion.yaml`(添加 `keyboard_reward_wrapper: rlt_policy_switch`)。

**验证**:
- 连接 spacemouse,运行 `python examples/embodiment/test_ur5e_env.py --robot_ip <ip>`。
- 检查 `infos` 包含 `rlt_switch_flags`(初始为 False,按 `b` 后为 True)、`intervene_action`、`intervene_flag`。

### 1.2. 实现 UR5e 夹爪控制

**当前**: `ur5e_controller.py:183-198` 只存储 `_target_gripper`;数字输出代码被注释。

**修复**:
- 取消注释并实现 Robotiq/UR 数字 I/O 或 Modbus 路径(取决于你的夹爪接线)。
- 更新 `get_state()` 读取实际夹爪位置(例如通过 Robotiq 2F-85 的输入寄存器)。
- 从真实硬件设置 `gripper_position` 和 `gripper_state`,而非硬编码 0。

**文件**:
- `rlinf/envs/realworld/ur5e/ur5e_controller.py`(`set_gripper_command`、`get_state`)。
- 参考:`rlinf/envs/realworld/common/gripper/robotiq_gripper.py`(Modbus 寄存器映射)。

**验证**:
- 在测试脚本中发送夹爪开/关指令,验证 `state.gripper_position` 变化。
- 确认 proprio[0] 不再是常量 0。

### 1.3. 验证观测键和相机

- 确保至少连接一个相机,`main_image_key: wrist_0` 正确映射。
- 环境 YAML 中 `is_dummy: False`。
- 检查 `env.reset()[0]` 有 `{"states": [25], "main_images": [H, W, 3], "task_descriptions": ["ur5e peg insertion"]}`。

**成果**: UR5e 环境现在满足真机 RLT 环境契约。

---

## 阶段 2:数据轨道 — 采集 UR5e 演示 & 归一化统计

**阻塞于**: 阶段 1(需要 `SpacemouseIntervention` wrapper 进行遥操作)。

### 2.1. 采集演示数据

**脚本**: `examples/embodiment/collect_real_data.py`(或 UR5e 专用变体,如果有)。

**配置**: 复制 `examples/embodiment/config/realworld_collect_data_ur5e.yaml` 并确保:
- `env: realworld_ur5e_peg_insertion`(已应用 wrapper)。
- `use_spacemouse: True`。
- `export_format: "lerobot"`。
- `data_collection.robot_type: "ur5e"`。
- `data_collection.save_path: /path/to/HF_LEROBOT_HOME/data/<ur5e_repo_id>`。

**采集**:
- 通过 spacemouse 遥操作采集 50-200 条插销演示。
- 检查 `state` 形状为 (25,)、`actions` 形状为 (7,)、`wrist_0` 图像被记录。

**LeRobot 格式**: 在 `HF_LEROBOT_HOME/` 下,结构为:
```
data/<ur5e_repo_id>/
  episode_000000.parquet
  ...
meta/<ur5e_repo_id>/
  info.json
  stats.safetensors(在 2.2 创建)
  videos_chunk_{0..N}/(如果录制)
```

### 2.2. 计算归一化统计

**脚本**: `toolkits/lerobot/calculate_norm_stats.py`。

**运行**:
```bash
python toolkits/lerobot/calculate_norm_stats.py \
  --config-name pi05_ur5e_state \
  --repo-id <ur5e_repo_id>
```

这会累积 `["state", "actions"]` 的运行统计,并将 `norm_stats.json` 写入 `config.assets_dirs / data_config.repo_id`。

**如果使用新 config_name**: 将 `pi05_ur5e_state` 添加到 `rlinf/models/embodiment/openpi/dataconfig/__init__.py:_CONFIGS`(见下面阶段 3.1)。如果复用 `pi05_franka_state`,脚本会写入其 asset 目录;稍后可在 Stage1/Stage2 YAML 中用 `openpi_data.norm_stats_path` 覆盖。

**成果**: 带有 UR5e 专用 min/max/mean/std 的 `norm_stats.json`,用于 25 维 state + 7 维 action。

---

## 阶段 3:模型轨道 — Stage 1 SFT + Stage 2 配置

**阻塞于**: 阶段 2(需要演示数据集 + 归一化统计)。

### 3.1. (可选)添加 UR5e openpi dataconfig

**为什么可选?** `LeRobotFrankaEEDataConfig` 是维度无关的(`FrankaEEInputs` 中无形状断言)。你可以复用 `pi05_franka_state`,只需通过 YAML 中的 `openpi_data` 覆盖 `repo_id` / `norm_stats_path`。只有当你想要不同的 `action_horizon`、`default_prompt` 或 asset 结构时才添加新配置。

**如果添加**(`rlinf/models/embodiment/openpi/dataconfig/__init__.py`):
```python
TrainConfig(
    name="pi05_ur5e_state",
    model=pi0_config.Pi0Config(
        pi05=True, action_horizon=20, discrete_state_input=True
    ),
    data=LeRobotFrankaEEDataConfig(  # 复用 Franka 的维度无关 input/output
        repo_id="<ur5e_repo_id>",     # 默认;可覆盖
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

注意:保持 `pi05_` 前缀(在 `openpi_action_model.py:1377` 通过子串匹配用于 token 长度)。

### 3.2. Stage 1 SFT 配置

**复制**: `examples/sft/config/realworld_rlt_stage1_sft_openpi_pi05.yaml` → `realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml`。

**修改**:
```yaml
runner:
  experiment_name: "realworld_rlt_stage1_sft_openpi_pi05_ur5e"

data:
  train_data_paths: "/path/to/HF_LEROBOT_HOME"  # 包含 data/ 和 meta/

actor:
  model:
    model_path: "/path/to/pi05_base_checkpoint"  # 或 pi05_franka_pretrained 如果微调
    num_action_chunks: 20
    num_steps: 4
    openpi:
      config_name: "pi05_ur5e_state"  # 或 "pi05_franka_state"
      use_rlt: True
      num_images_in_input: 1  # 或 2 如果有 extra_view 相机
    openpi_data:
      repo_id: "<ur5e_repo_id>"
      norm_stats_path: "/path/to/norm_stats.json"  # 显式路径
      default_prompt: "insert the peg in the hole"
```

**启动**:
```bash
bash examples/sft/run_vla_sft.sh realworld_rlt_stage1_sft_openpi_pi05_ur5e
```

**Checkpoint**: 将在 `logs/<run>/checkpoints/global_step_<N>/actor/` 生成。在 Stage 2 中使用此路径作为 `rlt_feature_model.model_path`。

### 3.3. Stage 2 配置

**复制**: `examples/embodiment/config/realworld_rlt_stage2_ac_mlp.yaml` → `realworld_rlt_stage2_ac_mlp_ur5e.yaml`。

**修改**:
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
        type: UR5e  # 必须匹配 scheduler/hardware/robots/ur5e.py 中的 @Hardware.register()

runner:
  experiment_name: "realworld_rlt_stage2_ac_mlp_ur5e"

rollout:
  rlt_feature_model:
    model_path: "/path/to/logs/<stage1_run>/checkpoints/global_step_<N>/actor"
    openpi:
      config_name: "pi05_ur5e_state"  # 或 "pi05_franka_state"
      num_images_in_input: 1
      state_indices: []  # 保留全部 25 维
    openpi_data:
      repo_id: "<ur5e_repo_id>"
      norm_stats_path: "/path/to/norm_stats.json"

actor:
  model:
    proprio_dim: 25  # UR5e 原始状态宽度
    action_dim: 7    # 6 个关节 + 夹爪
    num_action_chunks: 10
    ref_num_action_chunks: 20  # 必须匹配 Stage1 action_horizon
```

**启动**:
```bash
bash examples/embodiment/run_embodied_agent.sh realworld_rlt_stage2_ac_mlp_ur5e
```

---

## 阶段 4:集成 & 验证

### 4.1. 不训练的 Stage2 配置冒烟测试

设置 `runner.max_steps: 10` 并验证:
- Env worker 成功调用 `chunk_step`。
- Rollout worker 加载 Stage1 checkpoint 并提取 `rlt_obs` 无形状错误。
- `rlt_switch_flags` 默认为 False → `ref_chunk` 执行。
- 按 `b` 锁存 `rlt_switch_flags=True` → actor chunk 执行。
- `update_rlt_transitions` 仅在 `rlt_switch_flags=True` 时记录 `(z_rl, proprio, ref_chunk)` 三元组。

### 4.2. 运行完整 Stage2 训练

- 用 VLA `ref_chunk` 采集约 300 个 rollout step(预热)。
- 按 `b` 切换到 actor。
- 监控 `rlt_loss`(SAC)和成功率。
- 收敛后,actor 应在插销任务上匹配或超过 VLA `ref_chunk`。

### 4.3. 已知维度边界情况

- 如果 `proprio_dim: 25` 导致上游 OpenPI 错误,使用 `openpi.state_indices` 选择匹配 Franka 布局的 19 维子集(例如,`[0,13,14,15,16,17,18,19,20,21,22,23,24]` = 夹爪 + tcp_pose + tcp_vel)。
- 如果 `num_images_in_input: 1` 但你有 2 个相机,extra view 将被喂给 OpenPI(可能不匹配 checkpoint 期望)——要么设为 2,要么断开第二个相机。

---

## 风险缓解

| 风险 | 缓解措施 |
|---|---|
| 夹爪实现复杂 | 初始测试时使用无操作夹爪(固定打开);Stage2 仍可训练关节运动。运动工作后再在阶段 1.2 添加夹爪控制。 |
| 归一化统计与 Franka 不同 | 这是预期的——UR5e 关节范围不同。只要 Stage1/Stage2 使用**相同**的归一化统计,管线就是自洽的。 |
| Stage1 SFT 不收敛 | 验证演示质量(平滑轨迹、一致成功)。检查 `rlt_loss` 和 `vla_loss` 都下降。如果 VLA loss 发散,将 `rlt_alpha` 从 1.0 降至 0.5。 |
| `ref_chunk` 从不交给 actor | 验证 `keyboard_reward_wrapper: rlt_policy_switch` 在 env YAML 中,且 `KeyboardRLTPolicySwitchWrapper` 已应用。检查日志中的"Pedal 'b' pressed"。 |
| OpenPI checkpoint 不兼容 | Stage1 checkpoint 必须来自与 Stage2 `ref_num_action_chunks` 相同 `action_horizon` 的 `pi05_*` 配置。如果缺失,可以从上游 `pi05_base` checkpoint(physical-intelligence/pi0-base-1.0)开始 Stage1。 |

---

## 交付物总结

**阶段 1(环境)**:
- [ ] `apply.py` 中的 `apply_ur5e_wrappers()`。
- [ ] 更新的 `create_ur5e_peg_insertion_env` 工厂函数。
- [ ] `ur5e_controller.py` 中的夹爪实现。
- [ ] 在 infos 中验证 `rlt_switch_flags`、`intervene_action`。

**阶段 2(数据)**:
- [ ] `HF_LEROBOT_HOME/data/<ur5e_repo_id>/` 下的 UR5e 演示数据集。
- [ ] 计算的 `norm_stats.json`。

**阶段 3(模型)**:
- [ ] (可选)`pi05_ur5e_state` dataconfig 条目。
- [ ] `realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml`。
- [ ] `logs/.../global_step_<N>/actor/` 处的 Stage1 checkpoint。
- [ ] `realworld_rlt_stage2_ac_mlp_ur5e.yaml`。

**阶段 4(验证)**:
- [ ] 冒烟测试:VLA `ref_chunk` 执行,`b` 切换到 actor。
- [ ] 完整训练运行:actor 收敛并在插销上匹配/超过 VLA。

---

## 后续步骤

1. **立即**: 实施阶段 1(wrapper + 夹爪)。这解除数据采集阻塞。
2. **然后**: 采集演示(阶段 2),计算归一化统计。
3. **最后**: 运行 Stage1 SFT(阶段 3.2),然后 Stage2 训练(阶段 3.3)。

环境侧工作(阶段 1)是关键路径,现在就能开始。完成后,其余部分遵循 Franka RLT 方法,只需调整配置/维度。
