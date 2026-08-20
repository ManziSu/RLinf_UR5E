# 机械臂Home姿态重置功能说明

## 功能概述

在数据采集过程中，按 **R** 键可以将机械臂重置到home姿态（`reset_joint_qpos`配置的位置）。
该功能需要二次确认，防止误操作。

## 使用方法

1. **第一次按 R 键**：系统提示"再次按 [R] 确认重置机械臂到home姿态（3秒内有效），按其他键取消"
2. **3秒内再次按 R 键**：确认重置，机械臂开始移动到home姿态
3. **3秒内按其他键**：取消重置请求

## 技术实现

### 修改的文件

1. **rlinf/envs/realworld/common/keyboard/keyboard_listener.py**
   - 添加 `KEY_R` 到 `REQUIRED_KEY_NAMES` 以支持R键识别

2. **rlinf/envs/realworld/common/wrappers/keyboard_start_end_wrapper.py**
   - 添加 `HOME_RESET_CONFIRM_WINDOW_S = 3.0` 常量
   - 添加 `_home_reset_armed_ts` 和 `_home_reset_confirmed` 状态变量
   - 在 `step()` 方法中添加R键双击确认逻辑
   - 在 `info` 中添加 `home_reset_requested` 标志

3. **rlinf/envs/realworld/common/wrappers/keyboard_start_end_with_port_selection.py**
   - 同样的修改（支持端口选择模式）
   - 使用中文提示信息

4. **rlinf/envs/realworld/common/wrappers/spacemouse_with_keyboard_start_end.py**
   - 同样的修改（`keyboard_reward_wrapper: start_end_spacemouse` 走的是这个
     wrapper，`apply_ur5e_wrappers` 特判后直接 return，不会经过上面两个）

5. **examples/embodiment/collect_real_data.py**
   - 在数据采集主循环中检测 `home_reset_requested` 标志
   - 调用 `self.env.reset()` 触发整条 wrapper 链的 reset，最终走到
     `UR5eEnv.reset()` → `go_to_rest()`
   - 重置后重建 `EmbodiedTrajectoryBuilder`（当前这段轨迹会被丢弃）
   - 标志由 wrapper 自己一次性清除，runner 不需要再清

### 工作流程

```
用户按R键第一次
    ↓
键盘wrapper设置 _home_reset_armed_ts = 当前时间
    ↓
提示"再次按R确认"
    ↓
3秒内再次按R键
    ↓
键盘wrapper设置 _home_reset_confirmed = True
    ↓
info["home_reset_requested"] = True
    ↓
wrapper 立即清除 _home_reset_confirmed（一次性标志）
    ↓
collect_real_data.py检测到标志
    ↓
调用 self.env.reset() → UR5eEnv.reset() → go_to_rest()
    ↓
机械臂移动到home姿态，重建轨迹 builder
```

## 配置说明

该功能在以下配置下自动启用：
- `keyboard_reward_wrapper: start_end`
- `keyboard_reward_wrapper: start_end_spacemouse`（带端口选择）

无需额外配置，只要使用了上述keyboard wrapper即可。

## 安全特性

1. **二次确认**：3秒内需要按两次R键，防止误触发
2. **可取消**：确认窗口内按其他键可以取消重置请求
3. **夹爪安全**：`go_to_rest()` 会先打开夹爪，避免碰撞
4. **一次性**：一次双击只触发一次重置，标志不会 latch

⚠️  重置走的是完整的 `env.reset()`，wrapper 的 `_recording` 会被清掉、轨迹
builder 被重建，所以**正在录制但还没按 N 结束的那一段会丢失**。建议在 pre 阶段
（还没按 V，或已经按 N 收尾）再按 R。

## 与其他按键的交互

- **R 与 X 互不影响**：两个分支各自 `continue`，一个 armed 的 R 不会被 X 取消，
  反之亦然（可以先按 R 再按 X，然后按 R 仍然确认重置）
- **按R后按V/N/B/1-4**：取消home重置，执行对应的录制控制

## 注意事项

1. home重置会移动机械臂，确保周围无障碍物
2. 重置过程中不要手动移动机械臂或SpaceMouse
3. 重置到的姿态由配置文件中的 `reset_joint_qpos` 参数决定
4. 该功能仅在数据采集模式下可用（运行 `collect_real_data.py` 时）

## 日志示例

```
⚠️  再次按 [R] 确认重置机械臂到home姿态（3.0 秒内有效），按其他键取消。
🏠 已确认重置到home姿态，机械臂正在移动…
🏠 执行home姿态重置...
✅ 机械臂已重置到home姿态
```

或取消时：
```
⚠️  再次按 [R] 确认重置机械臂到home姿态（3.0 秒内有效），按其他键取消。
↩️  已取消home重置请求
```
