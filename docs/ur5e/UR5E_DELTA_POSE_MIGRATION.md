# UR5E末端位姿增量控制改造完成总结

## 概览

已将UR5E环境从**绝对关节位置控制**改为**末端位姿增量控制**（默认），使其与Franka环境保持一致。改动保持向后兼容，通过配置字段 `action_mode` 可选择控制模式。

---

## 改动内容

### 1. 核心环境 (`rlinf/envs/realworld/ur5e/ur5e_env.py`)

#### 新增配置字段
```python
action_mode: str = "delta_pose"  # "delta_pose" | "joint"
pose_action_scale: np.ndarray = [0.01, 0.01, 0.01, 0.02, 0.02, 0.02]  # m, rad
ee_pose_limit_min: Optional[list[float]] = None  # [x, y, z] m
ee_pose_limit_max: Optional[list[float]] = None  # [x, y, z] m
```

#### 动作空间
- **delta_pose模式**（默认）：`Box((-1, -1, -1, -1, -1, -1, -1), (1, 1, 1, 1, 1, 1, 1))`
  - `[dx, dy, dz, drx, dry, drz, gripper]` 归一化TCP增量
- **joint模式**（兼容）：`Box((joint_limits_low..., -1), (joint_limits_high..., 1))`
  - `[q1, q2, q3, q4, q5, q6, gripper]` 绝对关节位置（弧度）

#### 核心方法
- `_integrate_delta_pose(delta)`: 在测量TCP位姿上积分增量，应用安全框限制
- `_delta_pose_to_joint(action)`: 归一化增量 → 物理增量 → IK求解 → 关节目标
- `step(action)`: 根据 `action_mode` 分支处理，统一发送关节命令到控制器
- `get_tcp_pose()` / `get_action_scale()`: Cartesian遥操作包装器访问器

#### IK失败处理
- IK无解时保持当前关节位置（不动），记录警告
- 每个episode累计失败次数暴露在 `info["ik_failures"]` 中
- 重置时清零

---

### 2. SpaceMouse遥操作 (`rlinf/envs/realworld/common/wrappers/ur5e_spacemouse_intervention.py`)

#### 双模式适配
- **delta_pose模式**：
  - 读取 `config.pose_action_scale`
  - 将SpaceMouse物理增量（`pos_scale` m / `rot_scale` rad）归一化为 `[-1, 1]`
  - 直接输出，环境内部处理积分和IK
  - **不调用** `compute_ik`（由环境负责）
  
- **joint模式**（兼容路径）：
  - 在包装器内部积分TCP位姿
  - 调用 `controller.compute_ik` 求解关节目标
  - 输出 `[q1..q6, gripper]`

#### YAML配置不变
```yaml
spacemouse:
  pos_scale: 0.01   # 米/步
  rot_scale: 0.02   # 弧度/步
```
物理含义保持一致，包装器通过除以 `pose_action_scale` 转换为归一化单位。

---

### 3. 配置文件更新

#### `examples/embodiment/config/env/realworld_ur5e_peg_insertion.yaml`
```yaml
override_cfg:
  action_mode: "delta_pose"
  pose_action_scale: [0.01, 0.01, 0.01, 0.02, 0.02, 0.02]
  ee_pose_limit_min: [0.15, -0.40, 0.02]  # 必须根据工作单元调整！
  ee_pose_limit_max: [0.70, 0.40, 0.60]
```

**⚠️ 硬件部署前必须调整安全框边界！**

---

### 4. 数据配置 (`rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py`)

#### 文档更新
- 动作语义改为"归一化末端位姿增量"
- 类名 `UR5eJointDataConfig` 保持不变（向后兼容）
- 变换仍为pass-through（动作已经是归一化增量，无需rotation_6d转换或delta计算）

**⚠️ 重要**：`action_mode="joint"` 采集的旧数据集与 `action_mode="delta_pose"` 的新数据集**不兼容**，不可混用训练。

---

### 5. 包装器栈 (`rlinf/envs/realworld/common/wrappers/apply.py`)

#### GELLO遥操作明确拒绝
```python
if use_gello:
    raise NotImplementedError(
        "use_gello=True is not supported for UR5e: GelloIntervention "
        "assumes a quaternion TCP pose and Franka-style action_scale."
    )
```
- `GelloIntervention` 期望7D四元数姿态 + 3项 `[pos, ori, gripper]` 缩放
- UR5E报告6D轴角姿态 + 6项per-axis缩放
- 之前缺少访问器时会 `AttributeError`，现在有了访问器但语义不匹配，显式拒绝避免误驱动硬件

---

### 6. 测试脚本

#### `examples/embodiment/test_ur5e_env.py`
- 新增 `--action_mode` 参数
- 运动测试改为沿+x/-x往返（delta模式）
- 报告IK失败计数和位置漂移

#### `examples/embodiment/test_ur5e_rlt_wrappers.py`
- 扩展为覆盖两种模式
- delta_pose：验证包装器输出归一化增量，不调用IK
- joint：验证包装器调用IK输出绝对关节

---

## 向后兼容性

### 如何保持旧行为
在YAML中显式设置：
```yaml
override_cfg:
  action_mode: "joint"
```

### 不兼容的地方
1. **数据集**: joint模式采集的demo与delta_pose模式的demo**不可混用**
2. **GELLO遥操作**: 不再支持（之前也不能用，现在拒绝更明确）
3. **默认动作**: `action_mode="joint"` 下零动作会命令所有关节到0 rad（危险），旧代码如 `collect_real_data.py` 在遥操作空闲时发送 `np.zeros((1, 7))` 在delta_pose模式下安全（保持位置），在joint模式下**不安全**

---

## 安全改进

### 修复的隐患
**之前**: `collect_real_data.py` 在SpaceMouse空闲时发送 `action = np.zeros((1, 7))`，在joint模式下这命令所有关节到0弧度。

**现在**: delta_pose模式下零动作表示"不动"，消除了这一隐患。

### 新增保护
1. **工作空间限制**: `ee_pose_limit_min/max` 在IK前裁剪TCP目标位置
2. **IK失败保护**: 无解时保持当前位置而非跳变
3. **关节限位**: IK结果裁剪到关节限制范围
4. **配置验证**: `__post_init__` 检查配置合法性（安全框、缩放维度）

---

## 使用指南

### 数据采集
```bash
# delta_pose模式（推荐）
python examples/embodiment/collect_real_data.py \
    --config-name realworld_collect_data_ur5e

# 或显式指定：
# override_cfg.action_mode="delta_pose"
```

### RLT Stage 1 SFT
```yaml
# config中确保：
openpi_data:
  repo_id: "ur5e_peg_insertion_delta_pose"  # 新数据集ID，与joint数据集隔离
```

### RLT Stage 2
```yaml
env:
  train:
    override_cfg:
      action_mode: "delta_pose"
  eval:
    override_cfg:
      action_mode: "delta_pose"
```

### 硬件测试
```bash
# delta_pose模式（默认）
python examples/embodiment/test_ur5e_env.py --robot_ip 192.168.1.10

# joint模式（兼容测试）
python examples/embodiment/test_ur5e_env.py --robot_ip 192.168.1.10 --action_mode joint
```

---

## 与Franka的对比

| 项目 | Franka | UR5E (delta_pose) |
|------|--------|-------------------|
| 动作空间 | `[dx, dy, dz, drx, dry, drz, gripper]` | 相同 |
| 动作范围 | `Box((-1, -1, -1, -1, -1, -1, -1), (1, 1, 1, 1, 1, 1, 1))` | 相同 |
| 姿态表示 | 四元数增量（内部） | 轴角增量（内部） |
| 零动作 | 保持当前位置 | 保持当前位置 |
| IK求解 | Franka控制器 | UR RTDE `getInverseKinematics` |
| 控制频率 | 变量（step_frequency） | 500 Hz (RTDE) |
| 观测TCP姿态 | 7D 四元数 | 6D 轴角 |

### 主要差异
1. **姿态表示**: Franka用四元数，UR5E用轴角（两者都是增量，OpenPI数据变换都是pass-through）
2. **IK位置**: Franka在Franky控制器，UR5E在环境内调用RTDE接口
3. **包装器**: Franka用 `RelativeFrame` + `Quat2EulerWrapper`，UR5E不用（姿态表示不同）

---

## 已修改文件清单

### 核心环境
- `rlinf/envs/realworld/ur5e/ur5e_env.py` ✅
- `rlinf/envs/realworld/ur5e/ur5e_robot_state.py` （无需改动）
- `rlinf/envs/realworld/ur5e/ur5e_controller.py` （无需改动，IK接口已存在）
- `rlinf/envs/realworld/ur5e/tasks/peg_insertion_env.py` （无需改动）
- `rlinf/envs/realworld/ur5e/tasks/__init__.py` ✅ (文档)

### 包装器
- `rlinf/envs/realworld/common/wrappers/ur5e_spacemouse_intervention.py` ✅
- `rlinf/envs/realworld/common/wrappers/apply.py` ✅

### 配置
- `examples/embodiment/config/env/realworld_ur5e_peg_insertion.yaml` ✅
- `examples/embodiment/config/realworld_collect_data_ur5e.yaml` （已有注释，无需改动）
- `examples/embodiment/config/realworld_rlt_stage2_ac_mlp_ur5e.yaml` （已有注释，无需改动）

### 数据/模型
- `rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py` ✅
- `rlinf/models/embodiment/openpi/dataconfig/__init__.py` （注释已合理，无需改动）

### 测试
- `examples/embodiment/test_ur5e_env.py` ✅
- `examples/embodiment/test_ur5e_rlt_wrappers.py` ✅

### 文档（未修改，需单独更新）
- `docs/source-en/rst_source/examples/embodied/ur5e.rst` （需改"6-DOF absolute joint positions"为"normalized EE pose increments"）
- `docs/source-zh/rst_source/examples/embodied/ur5e.rst` （同上中文版）

---

## 测试建议

### 1. Dummy模式测试
```bash
python examples/embodiment/test_ur5e_env.py --dummy --action_mode delta_pose
python examples/embodiment/test_ur5e_env.py --dummy --action_mode joint
```

### 2. 离线包装器测试
```bash
# 需要gymnasium环境
python examples/embodiment/test_ur5e_rlt_wrappers.py
```

### 3. 硬件测试（谨慎！）
```bash
# 第一次运行前：
# 1. 调整 ee_pose_limit_min/max 到你的工作单元
# 2. 确保机械臂在安全初始位置
# 3. 准备急停

python examples/embodiment/test_ur5e_env.py --robot_ip <YOUR_IP>
```

观察：
- IK失败计数应为0或很少
- TCP位置应沿+x移动然后返回
- 最终漂移应<0.01m（IK误差）

### 4. 数据采集测试
```bash
# 短时测试（5个demo）
python examples/embodiment/collect_real_data.py \
    --config-name realworld_collect_data_ur5e \
    runner.num_data_episodes=5
```

检查：
- `intervene_action` 幅度在 [-1, 1] 范围内
- 动作应平滑连续（相邻步差异小）
- `info["ik_failures"]` 应接近0

---

## 迁移检查清单

- [x] 核心环境添加 `action_mode` 和 `pose_action_scale`
- [x] 实现 `_delta_pose_to_joint` 和 `_integrate_delta_pose`
- [x] 重构 `step()` 支持双模式
- [x] 添加 `get_tcp_pose` / `get_action_scale` 访问器
- [x] 动作空间根据模式初始化
- [x] IK失败处理和计数
- [x] SpaceMouse包装器双模式适配
- [x] 配置YAML更新（action_mode, pose_action_scale, ee_pose_limit）
- [x] 数据配置文档更新
- [x] 包装器栈GELLO明确拒绝
- [x] 测试脚本更新
- [x] 任务工厂文档更新
- [x] 规划文档完成
- [ ] 英文/中文RST文档更新（单独PR）
- [ ] 硬件验证（需要实际UR5E）

---

## 常见问题

### Q: 旧的joint模式数据集能在delta_pose模式下训练吗？
**A**: 不能。两种模式的动作语义完全不同（绝对关节 vs 归一化增量），混用会导致策略学到错误的映射。

### Q: 为什么不保留joint模式作为默认？
**A**: 
1. **安全**: joint模式下零动作危险（命令全关节到0）
2. **一致性**: Franka用delta_pose，统一更利于迁移学习
3. **符合直觉**: 增量控制更接近人类思维（"往那边移动一点"）

### Q: SpaceMouse手感会变吗？
**A**: 不会。`pos_scale` / `rot_scale` 保持相同物理含义（米/步，弧度/步），只是内部归一化方式不同。

### Q: 如何确认改动生效？
**A**: 观察日志：
```python
# delta_pose模式日志会有：
# "action_mode: delta_pose"
# "pose_action_scale: [0.01 0.01 0.01 0.02 0.02 0.02]"

# 动作幅度会在 [-1, 1]，而非 [-6.28, 6.28]
```

### Q: IK频繁失败怎么办？
**A**: 
1. 减小 `pose_action_scale`（例如减半到 `[0.005, 0.005, 0.005, 0.01, 0.01, 0.01]`）
2. 检查 `ee_pose_limit` 是否过于狭窄
3. 确认目标位姿在机械臂可达空间内

---

## 后续工作

1. **文档同步**: 更新英文/中文RST文档中的动作空间描述
2. **硬件验证**: 在实际UR5E上运行完整RLT流程
3. **性能对比**: 对比joint模式和delta_pose模式的BC/RL性能
4. **GELLO支持**: 如需GELLO，实现UR5E专用的 `UR5eGelloIntervention`（处理轴角姿态）

---

## 参考

- 规划文档: `.claude/plans/ur5e_delta_pose_control_plan.md`
- Franka增量控制: `rlinf/envs/realworld/franka/franka_env.py:301-370`
- UR5E IK接口: `rlinf/envs/realworld/ur5e/ur5e_controller.py:268-298`
- SpaceMouse遥操作参考: `rlinf/envs/realworld/common/wrappers/ur5e_spacemouse_intervention.py` (原joint模式实现)
