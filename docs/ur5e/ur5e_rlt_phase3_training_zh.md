# 阶段 3:UR5e RLT Stage1 SFT + Stage2 训练(操作手册)

本文档是阶段 3 的可执行操作手册,涵盖 **Stage1 SFT**(在 LeRobot 演示数据上微调
pi0.5)和 **Stage2 AC 训练**(冻结 Stage1 VLA 作为参考区块生成器,训练 MLP actor
在真机上用 SAC 强化学习)。

---

## 前置条件

- **阶段 2 已完成**:LeRobot 数据集(`${HF_LEROBOT_HOME}/<repo_id>`)和
  `norm_stats.json` 已准备好。
- **硬件**:Stage1 在 GPU 节点单机跑;Stage2 需要两个节点(一个 GPU 节点训练,
  一个 UR5e 节点采 rollout)。
- **基础 checkpoint**:`pi0.5` 的 JAX/PyTorch base checkpoint 已下载到
  `checkpoints/jax/pi05_base` 和 `checkpoints/torch/pi05_base`(或你的 pi0.5
  微调起点 checkpoint)。

---

## 阶段 3 新增/修正的配置文件

1. **Stage1 SFT 配置**:[realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml](examples/sft/config/realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml)
   - `action_horizon: 20`(via `model.num_action_chunks`,通过 `openpi_data.config_name`
     引用的 `pi05_franka_state` 里设定,等效于 `action_horizon`)
   - `proprio_dim: 25`, `action_dim: 7`(通过 dataconfig 传递)
   - `repo_id` / `norm_stats_path` 指向阶段 2 产物
   - RLT 联合 SFT 目标(`use_rlt: True`, `rlt_alpha: 1.0`)

2. **Stage2 训练配置**:[realworld_rlt_stage2_ac_mlp_ur5e.yaml](examples/embodiment/config/realworld_rlt_stage2_ac_mlp_ur5e.yaml)
   - `actor.model.proprio_dim: 25`(UR5e 的 25 维 state)
   - `actor.model.ref_num_action_chunks: 20`(必须等于 Stage1 的 `action_horizon`)
   - `rollout.rlt_feature_model.model_path` 指向 Stage1 checkpoint 的 `actor` 子目录
   - `env` 用 `realworld_ur5e_peg_insertion`,`keyboard_reward_wrapper: rlt_policy_switch`

3. **(可选)UR5e dataconfig 条目**:[rlinf/models/embodiment/openpi/dataconfig/__init__.py](rlinf/models/embodiment/openpi/dataconfig/__init__.py)
   - 新增 `pi05_ur5e_state` 条目,让 UR5e 有单独的 assets/default_prompt 管理。
   - **不是必需的**:`pi05_franka_state` 对维度无断言,已能吃 UR5e 25 维 state。
   - 若用此条目,Stage1/Stage2 配置里的 `config_name` 改为 `"pi05_ur5e_state"`。

---

## 关键维度对齐检查表

RLT 的 Stage1→Stage2 切换依赖以下维度严格对齐,**不对齐会导致运行时 shape
mismatch 或静默错误**。训练前验证:

| 维度 | Stage1 位置 | Stage2 位置 | UR5e 值 |
|---|---|---|---|
| **action_dim** | `openpi_data` 通过 dataconfig 推断 | `actor.model.action_dim` | **7** |
| **proprio_dim** | `openpi_data` 通过 dataconfig 推断 | `actor.model.proprio_dim` | **25** |
| **action_horizon** | `model.num_action_chunks`<br>(dataconfig 的 `action_horizon` 字段) | `actor.model.ref_num_action_chunks` | **20** |
| **num_action_chunks** | (Stage1 不关心) | `actor.model.num_action_chunks` | **10** |

> **action_horizon vs num_action_chunks**:
> - `action_horizon`(Stage1)= VLA 每次生成的参考区块长度(20 步)。
> - `num_action_chunks`(Stage2)= MLP actor 每次输出的行动区块长度(10 步)。
> - `ref_num_action_chunks`(Stage2)= Stage1 生成的区块长度,**必须等于 Stage1 的
>   action_horizon**(20),否则 VLA 输出与 actor 输入 shape 不匹配。

---

## Stage1:SFT 微调(单机 GPU)

### 步骤 1:填写配置

编辑 [realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml](examples/sft/config/realworld_rlt_stage1_sft_openpi_pi05_ur5e.yaml):

```yaml
data:
  train_data_paths: "/path/to/HF_LEROBOT_HOME/ur5e_peg_insertion_rlt_stage1"

actor:
  model:
    model_path: "/path/to/pi05_base_or_finetuned_checkpoint"
    openpi_data:
      repo_id: "ur5e_peg_insertion_rlt_stage1"
      norm_stats_path: "/path/to/assets/ur5e_peg_insertion_rlt_stage1/norm_stats.json"
    openpi:
      config_name: "pi05_franka_state"  # 或 "pi05_ur5e_state" 若你启用了
```

关键点:
- `train_data_paths` 直接指向 LeRobot 数据集根目录(包含 `data/` 和 `meta/`)。
- `norm_stats_path` 显式指定,避免从旧 checkpoint 读到不匹配的统计。
- `repo_id` 同时充当 norm-stats 的 asset id;Stage2 配置里必须保持一致。

### 步骤 2:运行 Stage1 SFT

```bash
export EMBODIED_PATH=$(pwd)/examples/embodiment
cd examples/sft
bash train_sft.sh realworld_rlt_stage1_sft_openpi_pi05_ur5e
```

训练产物:
```
../results/checkpoints/global_step_<N>/
  actor/          # <-- Stage2 的 rlt_feature_model.model_path 指向这里
  ...
```

记下最终 checkpoint 的 `actor` 子目录绝对路径,Stage2 需要它。

### 步骤 3:验证 checkpoint 可加载

```bash
python -c "
import torch
ckpt_path = '/path/to/logs/.../checkpoints/global_step_20000/actor'
# 验证 FSDP actor 子目录结构
print('actor contents:', sorted(os.listdir(ckpt_path)))
# 粗略验证能否加载(不实例化完整模型,避免依赖问题)
cfg = torch.load(f'{ckpt_path}/model_state_dict/cfg.pt', map_location='cpu')
print('cfg keys:', cfg.keys())
"
```

---

## Stage2:AC 训练(双节点:GPU + UR5e)

Stage2 训练循环中,GPU 节点的 actor 训 MLP policy,同时 UR5e 节点的 rollout worker
用**冻结的 Stage1 VLA**(作为参考区块生成器)+ **可训练的 Stage2 MLP**(从 actor
同步过来)在真机上采 transitions,回传给 actor 做 off-policy Q-learning。

### 步骤 1:填写配置

编辑 [realworld_rlt_stage2_ac_mlp_ur5e.yaml](examples/embodiment/config/realworld_rlt_stage2_ac_mlp_ur5e.yaml):

```yaml
cluster:
  node_groups:
    - label: ur5e
      hardware:
        configs:
          - robot_ip: "192.168.1.10"      # 你的 UR5e IP
            camera_serials: ["<serial>"]  # RealSense 序列号
            camera_type: "realsense"

env:
  train:
    use_spacemouse: True
    spacemouse:
      pos_scale: 0.01   # 训练时仍可通过 spacemouse 介入(按 'b' 触发 handoff)
      rot_scale: 0.02
    override_cfg:
      target_ee_pose: [0.3, 0.0, 0.3, -3.14, 0.0, 0.0]  # 插销目标位姿
      gripper_port: "/dev/ttyUSB0"  # Robotiq 串口

rollout:
  rlt_feature_model:
    model_path: "/path/to/logs/ur5e_rlt_stage1_sft/checkpoints/global_step_20000/actor"
    openpi_data:
      repo_id: "ur5e_peg_insertion_rlt_stage1"
      norm_stats_path: "/path/to/assets/ur5e_peg_insertion_rlt_stage1/norm_stats.json"
    openpi:
      config_name: "pi05_franka_state"  # 与 Stage1 一致
```

关键点:
- `rlt_feature_model.model_path` **只能**指向 Stage1 checkpoint 的 `actor` 子目录,
  **不能**指向 Stage2 的 checkpoint(那是 MLP head,不是 VLA)。
- `repo_id` / `norm_stats_path` / `config_name` 必须与 Stage1 完全一致。
- `actor.model.ref_num_action_chunks: 20` 必须等于 Stage1 的 `action_horizon`。

### 步骤 2:运行 Stage2 训练

```bash
export EMBODIED_PATH=$(pwd)/examples/embodiment
cd examples/embodiment
bash run_embodiment.sh realworld_rlt_stage2_ac_mlp_ur5e
```

训练循环:
1. UR5e 节点 rollout worker 加载冻结的 Stage1 VLA + 初始随机 MLP。
2. VLA 生成 20 步参考区块,MLP 根据参考区块 + 当前 obs 输出 10 步行动。
3. 人遥操作或按 `b` 键 → `rlt_switch_flags=True` → MLP 控制权交接给 actor。
4. 采到的 transitions(obs, ref_action, robot_action, reward, done)回传 GPU 节点。
5. GPU 节点 actor 用 SAC 训 MLP,critic 评估 Q 值,target network 软更新。
6. 新 MLP 权重通过 `weight_syncer` 同步回 rollout worker,继续下一轮采样。

### 步骤 3:监控与调参

- **训练曲线**:TensorBoard `../results/realworld_rlt_stage2_ac_mlp_ur5e/`,关注
  `actor_loss`、`critic_loss`、`reward_mean`、`success_rate`。
- **VLA vs MLP 控制时长**:`rlt_switch_flags` 为 False 时是 VLA 引导,True 时是
  MLP 控制。初期 VLA 主导;随训练 MLP 逐渐接管更多步数。
- **超参调节**:
  - `q_weight` / `bc_weight`:Q 权重过大会过度探索;BC 权重过大会退化成监督学习。
  - `reference_dropout_prob: 0.5`:50% 概率丢掉参考区块,逼 MLP 学会独立决策。
  - `gamma: 0.96`:折扣因子,插销任务的时间跨度不长,0.96 合理。

---

## 常见问题排查

| 现象 | 排查 |
|---|---|
| Stage1 SFT 报 shape mismatch | 确认 `norm_stats.json` 是用同一个 `repo_id` 的数据算的;确认 LeRobot 数据集的 state 是 25 维 |
| Stage2 报 `ref_action` shape 不对 | 确认 `actor.model.ref_num_action_chunks` == Stage1 `action_horizon`(都是 20) |
| Stage2 加载 VLA 失败 | 确认 `rlt_feature_model.model_path` 指向 Stage1 checkpoint 的 `actor` 子目录,**不是** Stage2 checkpoint |
| rollout worker 上机械臂不动 | 确认 `keyboard_reward_wrapper: rlt_policy_switch`;按 `b` 键触发 handoff;看日志 "rlt_switch_flags" |
| MLP 输出全是 NaN | 检查 `precision: fp32`(Q-learning 需要);降低 `lr`;检查 replay buffer 是否有脏数据 |
| 训练中途 success_rate 掉到 0 | Q-网络发散常见;降 `q_weight`;增大 `tau`(软更新更慢);检查 target network 是否正常更新 |

---

## 阶段 3 完成判据(交付物)

- [ ] Stage1 SFT 跑完 20000 步,checkpoint 产出于
      `logs/.../checkpoints/global_step_20000/actor`。
- [ ] Stage2 训练至少跑 2000 episodes 或 success_rate 稳定在 >80%(插销任务),
      产出最终 actor checkpoint。
- [ ] TensorBoard 曲线显示 `actor_loss` 收敛、`reward_mean` 上升、`rlt_switch_flags`
      占比从 ~0% 升到 >50%(说明 MLP 逐渐接管控制权)。

---

## 与原 Franka RLT 的差异汇总

| 维度 | Franka | UR5e | 备注 |
|---|---|---|---|
| **action_dim** | 7 | 7 | 同(6 自由度 + 夹爪) |
| **proprio_dim** | 19 | **25** | UR5e 多了 6 维 `tcp_velocity` |
| **action_horizon** | 20 | 20 | 保持一致(参考区块长度) |
| **num_action_chunks** | 10 | 10 | 同(MLP 输出长度) |
| **env wrapper 栈** | RelativeFrame + Quat2EulerWrapper + GripperCloseEnv | **无**(直接用关节空间) | UR5e 不需 Cartesian wrapper |
| **SpaceMouse 遥操作** | 直接输出 TCP delta | **IK 映射**(UR5eSpacemouseIntervention) | UR5e 是关节空间,需 IK |
| **采集键盘控制** | start_end(脚踏板) | start_end(脚踏板) | 同 |
| **Stage2 键盘控制** | rlt_policy_switch | rlt_policy_switch | 同 |

---

## 后续优化方向(可选)

1. **增大 Stage1 数据集**:50 条演示可能不够;采 200~500 条更平滑、多样的演示,
   Stage1 泛化会更好。
2. **调整 action_horizon**:20 是 Franka 的经验值;UR5e 插销若需更长规划,可试
   30~50(Stage1 和 Stage2 同步改)。
3. **启用 DRQ**(Data Regularized Q):Stage2 配置里 `enable_drq: True`,对 Q-网络
   正则化,减少过拟合。
4. **双相机**:若接了第二个 RealSense 作 `extra_view`,Stage1/Stage2 配置里
   `num_images_in_input: 2`,vision feature 会更丰富。
5. **LoRA 微调**:Stage1 如果 GPU 显存不够,可设 `is_lora: True`,只调 LoRA 层。

---

## 参考文档

- [阶段 2:数据采集快速上手](UR5E_DATA_COLLECTION.md)、[SpaceMouse 采集设置](SPACEMOUSE_SETUP.md)
- [阶段 1:RLT wrapper 接入 UR5e](完成,代码已 merge)
- [原 Franka RLT 配置](examples/embodiment/config/realworld_rlt_stage2_ac_mlp.yaml)
- [原 Franka Stage1 配置](examples/sft/config/realworld_rlt_stage1_sft_openpi_pi05.yaml)
