# Stage2 键盘人工奖励使用指南（RLT）

## 为什么这么做

四端口任务板的成功判据没法用一个 `target_ee_pose` 表达：板子有角度偏移，四个端口的拔出目标位姿各不相同，而 [ur5e_env.py:768-807](../rlinf/envs/realworld/ur5e/ur5e_env.py#L768-L807) 的几何奖励只比对单个常量位姿（位置容差 2 cm、姿态容差 0.1 rad）。位姿不对就全程 `reward ≡ 0`，critic 学不到东西，`q_weight` 那一项等于噪声，退化成纯 BC。

改成人工按键打分后，成功由人实时判断，和 Stage1 采集时按 `n` 标记成功的标准一致。

## RLT 的 actor 门控必须保留

RLT 的核心是 `rlt_switch_flags`（[route.py:130-143](../rlinf/algorithms/rlt/route.py#L130-L143)）：

```python
routed_actions = torch.where(rlt_switch_flags, actions, ref_actions)
record_transition = rlt_switch_flags   # 只有 True 的步骤进 replay buffer
```

- `False` → 冻结的 pi0.5 驱动机械臂，**不记 transition**
- `True` → Stage2 actor 驱动，记 transition 训练

**Stage2 的 AC MLP head 是从零初始化的**（`actor.model.model_path: null`），所以不能让它一开始就接管机械臂——随机参数的头会对着插着线缆的任务板输出随机 TCP 增量。这也是学不动的：buffer 里全是垃圾动作，你只能一直打 -1，critic 只学到"什么都不好"。

按 `b` 交棒就是为这个设计的：pi0.5 负责接近和抓取，你在进入关键阶段（已夹住线缆、准备拔出）时按 `b`，只有这一段进 buffer。这正是 RLT 的前提——teacher 处理简单段，student 学接触密集的难段。

⚠️ **realworld 路径没有自动 warmup**。`build_rlt_route`（[route.py:239-245](../rlinf/algorithms/rlt/route.py#L239-L245)）只在 `env_type == MANISKILL_RLT` 时返回带 schedule 的 `SimulatorRLTRoute`（见 [transition.py:24-35](../rlinf/algorithms/rlt/transition.py#L24-L35)），你的配置没设 `env_type`，拿到的是裸 `RealworldRLTRoute`，`warmup_updates` 不生效。**按键是随机 actor 和硬件之间唯一的闸门。**

## 按键表

| 按键 | 作用 |
|------|------|
| **b** | 交棒给 Stage2 actor（`rlt_switch_flags` 置 True）。按下前由 pi0.5 驱动且不记 transition。每次 reset 复位 |
| **j** | 奖励 −1.0，终止 episode（碰撞、卡住、方向错） |
| **k** | 奖励 0.0，继续（进行中，暂时没什么可说） |
| **l** | 奖励 +1.0，终止 episode（线缆拔出、TCP 收回到位） |
| **1**-**4** | 选端口，切换 prompt |
| **v** | 打印按键表 |

奖励键刻意避开了 `a`/`c`：`KeyboardRewardDoneWrapper` 用 a/b/c 打分，那里的 `b` 是"中性奖励"，这里的 `b` 是"交棒 actor"，同排容易误触把闸门打开。j/k/l 在 `use_keyboard: False` 时不与 `KeyboardTCPIntervention` 的姿态控制冲突。

不按键的步骤奖励为 0（`always_replace` 模式）。

## 一个完整 episode

```
1. reset → pi0.5 开始驱动，rlt_switch_flags = False
2. 按 '2' 选端口 2 → prompt "pull out peg from port 2"
3. pi0.5 接近端口、夹爪抓住线缆      ← 这一段不记 transition
4. 你判断进入关键阶段 → 按 'b'       ← actor 接管，开始记 transition
5. actor 执行拔出，中间步骤按 'k'（或不按，都是 0）
6. 线缆完全拔出、TCP 收回 → 按 'l'  → reward +1.0，终止
7. auto_reset，rlt_switch_flags 复位 False，端口 2 保持选中
```

夹爪卡住时在第 5 步立刻按 `j`：reward −1.0 并终止，避免持续错误动作伤硬件。

## 奖励聚合

一个 transition 覆盖 10 步（`num_action_chunks: 10`），单步奖励按 `gamma: 0.96` 折扣求和（[fsdp_rlt_ac_policy_worker.py:266-272](../rlinf/workers/actor/fsdp_rlt_ac_policy_worker.py#L266-L272)）：

```python
reward_target   = Σ γ^i · r_i                        # i = 0..9
target_q_values = reward_target + not_done · γ^10 · q_next
```

按键时机影响折扣幅度：第 0 步给 +1 贡献 1.0，第 9 步给 +1 贡献 γ⁹ ≈ 0.69。所以**在动作真正完成时才按 `l`**，中间按 `k`。

奖励只进 critic。actor 通过 `q_weight: 0.1` / `bc_weight: 5` 间接受影响：

```
actor_loss = -0.1 · Q + 5 · BC
```

BC 权重是 Q 的 50 倍，属于强模仿约束下的小幅 RL 微调。

⚠️ `algorithm.rlt_schedule` 在配置里不存在，所以 [fsdp_rlt_ac_policy_worker.py:166-214](../rlinf/workers/actor/fsdp_rlt_ac_policy_worker.py#L166-L214) 的权重 ramp 也不生效，从第 0 步就是恒定的 0.1 / 5。等看到第一批学习曲线后，可以考虑加一个 `warmup_bc_weight` 高于 5 的 `rlt_schedule` 块。

## 改动的文件

- [realworld_rlt_stage2_ac_mlp_ur5e.yaml](../examples/embodiment/config/realworld_rlt_stage2_ac_mlp_ur5e.yaml)：`keyboard_reward_wrapper: single_stage`（原 `rlt_policy_switch`）、新增 `reward.reward_mode: per_step`
- [keyboard_reward_with_port_selection.py](../rlinf/envs/realworld/common/wrappers/keyboard_reward_with_port_selection.py)：新 wrapper = `KeyboardRLTPolicySwitchWrapper` + 人工奖励
- [apply.py](../rlinf/envs/realworld/common/wrappers/apply.py)：`single_stage` + `enable_port_selection: True` 解析到新 wrapper

`total_num_envs: 1` 必须保持——键盘只有一套，多环境并发会争抢同一个 evdev 设备。

## 启动

```bash
cd /DATA/disk1/mansu3/RLinf/RLinf_UR5E

# 先确认 Stage1 checkpoint 路径（配置第 247 行 rlt_feature_model.model_path）
python examples/embodiment/train_embodied_agent.py \
    --config-name realworld_rlt_stage2_ac_mlp_ur5e
```

起来后先按 `v`，能打印按键表说明键盘监听正常。

## 故障排查

### 键盘无响应

`KeyboardListener` 用 evdev 直接读 `/dev/input/event*`（不是 stdin），所以在 Ray actor 里能用，但要求读权限：

- **权限不足**：报 `Permission denied for: /dev/input/eventX`。把运行用户加入 `input` 组，或配 udev 规则
- **多个键盘设备**：报 `Multiple keyboard-capable devices`，需要设 `RLINF_KEYBOARD_DEVICE`，建议用 `/dev/input/by-id/...` 路径（重启后不变）
- **缺 evdev 包**：报 `KeyboardListener requires the 'evdev' package`

### 端口选择不生效

prompt 始终是默认的 "pull out peg from port 1"：确认配置里 `enable_port_selection: True`，以及 `info["dynamic_task_description"]` 没被后续 wrapper 覆盖（`RealWorldEnv._wrap_obs` 用它覆盖 `obs["task_descriptions"]`）。

### 奖励全是 0

按 `l`/`j` 前没按 `b`：这时 actor 没接管，步骤不记 transition，wrapper 会在日志里提示这一步没被记录。先按 `b` 再打分。

### critic 不收敛

稀疏奖励 + `γ^10 ≈ 0.665` 的 bootstrap 衰减，加上成功率低时正样本不足。可以先用 SpaceMouse 干预提高成功率，或把 `bc_weight` 从 5 提到 10 让 BC 更主导。
