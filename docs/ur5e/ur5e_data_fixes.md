# UR5e 数据清理修复总结

## 修复的三个问题

### 1. State rotvec ±π 符号翻转

**问题描述：**
- UR5e 的 RTDE 接口返回轴角表示（rotation vector），在 `|rotvec| ≈ π` 时存在符号模糊性
- 同一个物理姿态可以用 `rotvec` 或 `-rotvec` 表示（等价于 `2π - θ` 绕反向轴旋转）
- 在数据集中表现为：state 的第 10-12 维（TCP 姿态）在连续帧间整体跳变约 2π
- 例如 `[1.976, -2.442, 0.008]` 突然变为 `[-1.976, 2.442, -0.009]`，实际上是同一姿态

**污染效果：**
- 归一化统计量被污染（均值/方差计算包含虚假的大跳变）
- 策略在这些帧看到虚假的巨大姿态变化，无法学习平滑的轨迹

**修复方案：**
- 将 rotvec（3维）转换为 rotation 6D（旋转矩阵前两列，6维）
- Rot6d 对两种符号约定都映射到同一表示，移除了歧义
- 实现位置：`UR5eStateRot6d` transform（[ur5e_dataconfig.py:205-275](rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py#L205-L275)）
- 集成位置：`UR5eDataConfigFactory.create()` 的 `data_transforms` pipeline（[line 175](rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py#L175)）
- State 维度变化：19维（原始）→ 22维（rot6d）
  - `[gripper(1), tcp_force(6), xyz(3), rotvec(3), vel(6)]` → `[gripper(1), tcp_force(6), xyz(3), rot6d(6), vel(6)]`

**验证：**
```python
# 两个相反的 rotvec 映射到相同的 rot6d
rotvec_a = [1.976, -2.442, 0.008]
rotvec_b = [-1.976, 2.442, -0.009]
assert np.allclose(rotvec_to_rot6d(rotvec_a), rotvec_to_rot6d(rotvec_b))
```

---

### 2. 夹爪动作死区的状态记忆

**问题描述：**
- UR5e 环境将 `|gripper_cmd| < threshold` 解释为"保持上一状态"，而不是"不动作"
- 实现位置：[ur5e_env.py:670-682](rlinf/envs/ur5e/ur5e_env.py#L670-L682)
- 这使得夹爪通道成为**带记忆的量**，不是观测的函数
- 相同的画面下，`action[6] = 0.0` 可能意味着"保持张开"也可能意味着"保持闭合"
- 策略无法从当前观测推断出正确的夹爪指令

**数据示例：**
```
t=0:  action[6] = 1.0   (张开)
t=1:  action[6] = 0.0   (死区 → 保持张开)
t=2:  action[6] = -1.0  (闭合)
t=3:  action[6] = 0.0   (死区 → 保持闭合)
```

**修复方案：**
- 前向填充（forward-fill）夹爪通道：将死区值替换为上一次有效指令
- 实现函数：`forward_fill_gripper()` ([ur5e_episode_clean.py:75-130](rlinf/data/postprocess/ur5e_episode_clean.py#L75-L130))
- 转换后的数据：
```
t=0:  action[6] = 1.0   (张开)
t=1:  action[6] = 1.0   (显式：保持张开)
t=2:  action[6] = -1.0  (闭合)
t=3:  action[6] = -1.0  (显式：保持闭合)
```
- 集成位置：`CollectEpisode._clean_ur5e_episode()` ([collect_episode.py:622-653](rlinf/envs/wrappers/collect_episode.py#L622-L653))

---

### 3. 首尾空闲帧污染

**问题描述：**
- 遥操作采集循环在操作者接管前和释放控制后仍在用零动作步进环境
- 表现为 `intervene_flag` 为 `False` 的首尾帧块，这些帧不是人类示范
- 例如：frames 0-5 和 104-108（`intervene_flag` 首次 `True` 在 t=6，末次在 t=103）
- 直接训练会教策略在任务开头和结尾**原地发呆**

**修复方案：**
- 按 `intervene_flag == True` 裁剪 episode 的首尾边界
- 实现函数：`trim_idle_boundary()` ([ur5e_episode_clean.py:133-212](rlinf/data/postprocess/ur5e_episode_clean.py#L133-L212))
- 保留 episode **内部**的零动作帧（操作者真实的停顿/等待）
- 仅裁剪**边界**上的连续零动作块
- 集成位置：`CollectEpisode._clean_ur5e_episode()` 调用 `clean_ur5e_episode()`

---

## 集成流程

修复已集成到数据采集流水线：

```
UR5eRobotEnv.step()
    ↓ (raw observations + actions)
CollectEpisode._buffer_to_lerobot_ep()
    ↓
CollectEpisode._clean_ur5e_episode()  ← 问题 2 & 3 修复
    ├─ trim_idle_boundary()           (去除首尾空闲帧)
    └─ forward_fill_gripper()         (修复夹爪死区)
    ↓
LeRobotDatasetWriter.add_episode()
    ↓ (保存到 LeRobot 格式)
OpenPi DataConfig.create()
    ↓
UR5eStateRot6d()                      ← 问题 1 修复
    ↓ (rotvec → rot6d)
UR5eJointInputs()
    ↓
Model training
```

**执行顺序：**
1. **采集时**（`CollectEpisode`）：问题 2 & 3 修复（夹爪 + 首尾裁剪）
2. **训练时**（`UR5eDataConfigFactory`）：问题 1 修复（rotvec → rot6d）

---

## 验证方法

### 单元测试
```bash
source .venv/bin/activate
python -m pytest tests/unit_tests/test_ur5e_data_cleaning.py -v
```

测试覆盖：
- `TestRotvecToRot6d`: 验证相反 rotvec 映射到相同 rot6d
- `TestGripperForwardFill`: 验证死区继承上一指令
- `TestTrimIdleBoundary`: 验证首尾零帧被裁剪
- `TestCleanUr5eEpisode`: 验证组合清理流程

### 端到端验证
采集一个短 episode 后运行：
```bash
python scripts/verify_ur5e_fixes.py /path/to/dataset/rank_0/id_0
```

检查项：
- State 维度是否为 22（rot6d）而非 19（raw rotvec）
- 夹爪通道是否全为 ±1.0（无死区值）
- Episode 首尾是否有运动（无空闲帧）

---

## 相关文件

### 核心实现
- [rlinf/data/postprocess/ur5e_episode_clean.py](rlinf/data/postprocess/ur5e_episode_clean.py) - 清理函数
- [rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py](rlinf/models/embodiment/openpi/dataconfig/ur5e_dataconfig.py) - Rot6d 转换
- [rlinf/envs/wrappers/collect_episode.py](rlinf/envs/wrappers/collect_episode.py) - 集成点

### 测试和验证
- [tests/unit_tests/test_ur5e_data_cleaning.py](tests/unit_tests/test_ur5e_data_cleaning.py) - 单元测试
- [scripts/verify_ur5e_fixes.py](scripts/verify_ur5e_fixes.py) - 端到端验证脚本

### 工具函数
- [rlinf/utils/rot6d.py](rlinf/utils/rot6d.py) - Rotvec ↔ Rot6d 转换

---

## 影响评估

**修复前：**
- 策略看到虚假的 ±2π 姿态跳变
- 夹爪通道是隐状态，无法从观测预测
- 训练数据包含"在开头/结尾原地不动"的负样本

**修复后：**
- 姿态表示连续（rot6d 无歧义）
- 夹爪指令是观测的纯函数
- 训练数据只包含真实的操作示范

**预期效果：**
- 更稳定的归一化统计量
- 策略能学到平滑的姿态轨迹
- 夹爪操作更可靠
- Episode 长度更准确（无填充帧）
