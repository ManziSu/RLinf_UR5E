# SpaceMouse 数据采集设置指南

## 📝 概述

已成功为 UR5e 数据采集系统集成 SpaceMouse 支持，可以获得连续平滑的动作数据，改善之前键盘控制导致的动作稀疏问题。

## ✅ 已完成的工作

1. **创建了组合控制 Wrapper**: `SpacemouseWithKeyboardStartEnd`
   - SpaceMouse: 6自由度连续控制 + 左/右键控制夹爪
   - 键盘: 录制控制（v/n/1-4/x）

2. **更新了配置系统**: 修改了 `apply_ur5e_wrappers` 函数支持新模式

3. **修改了配置文件**: `realworld_collect_data_ur5e.yaml` 已设置为 SpaceMouse 模式

## 🎮 控制方式

### SpaceMouse 控制
- **XYZ 平移**: 推拉/左右/上下 → 控制机械臂 TCP 位置
- **旋转**: 默认只保留绕 Z 轴（yaw），roll/pitch 锁死；见
  [旋转轴锁定](#旋转轴锁定)
- **左键**: 关闭夹爪
- **右键**: 打开夹爪
- **松手**: 0.5秒后自动停止（保持当前位置）

### 键盘控制（仅用于录制管理）
- **v**: 开始录制（显示端口选择菜单）
- **1-4**: 选择端口号
- **n**: 结束录制（标记为成功）
- **b**: 增加段标记（segment_id）
- **x** (两次): 提前退出采集
- **其他键**: 取消退出请求

## 🚀 使用步骤

### 1. 测试 SpaceMouse 连接

```bash
cd /home/pksun/UR_programs/RLinf/RLinf_UR5E
source .venv/bin/activate
python Test_UR/test_spacemouse.py
```

**预期输出**:
- 移动 SpaceMouse 应该看到 6-DOF 数值变化
- 按左/右键应该看到按钮状态变化

**如果报 `Failed to open device`**（设备能被识别、打印 `SpaceMouseWirelessNew found`，但打不开）:

pyspacemouse 经 hidapi 访问 `/dev/hidraw*`，**不走** `/dev/input/js0`。所以
`js0` 可读、用户已在 `input` 组都不能说明问题已解决 — 往 joystick 方向查会白费时间。

```bash
# 1. 确认 USB vendor id（本机 SpaceMouse Wireless BT 是 256f:c63a）
lsusb | grep -i 3dconnexion

# 2. 看 hidraw 权限，默认 crw------- root root，hidapi 打不开
ls -la /dev/hidraw*

# 3. 加 udev 规则放权给 vendor 256f（3Dconnexion）
echo 'KERNEL=="hidraw*", ATTRS{idVendor}=="256f", MODE="0666", GROUP="plugdev"' \
  | sudo tee /etc/udev/rules.d/99-spacemouse.rules
sudo udevadm control --reload-rules
sudo udevadm trigger

# 4. 复查：对应的 /dev/hidrawN 应变成 crw-rw-rw- root plugdev
ls -la /dev/hidraw*
```

规则不生效时重新插拔一次 SpaceMouse 的 USB 接收器。

### 2. 开始数据采集

```bash
cd /home/pksun/UR_programs/RLinf/RLinf_UR5E
source .venv/bin/activate

# 运行数据采集
python examples/embodiment/collect_real_data.py \
    --config-name realworld_collect_data_ur5e
```

### 3. 数据采集流程

1. **等待系统启动** - 相机和机器人初始化
2. **按 v** - 启动录制，显示端口选择菜单
3. **按 1-4** - 选择要拔出 peg 的端口
4. **使用 SpaceMouse** - 平滑控制机械臂完成任务
   - 连续移动可获得平滑轨迹
   - 左/右键控制夹爪开合
5. **按 n** - 结束录制，保存为成功 episode
6. **重复 2-5** - 继续采集更多数据

## 🔧 参数调整

在 `realworld_collect_data_ur5e.yaml` 中可以调整灵敏度：

```yaml
spacemouse:
  pos_scale: 0.01      # 位置灵敏度（米/单位）
  rot_scale: 0.02      # 旋转灵敏度（弧度/单位）
  rotation_axes: z     # 放开哪些旋转轴，默认只留绕 Z（yaw）
  intervene_hold_s: 0.5  # 松手后保持时间
```

**调整建议**:
- 精细操作（插peg）: `pos_scale: 0.005`, `rot_scale: 0.01`
- 快速移动: `pos_scale: 0.02`, `rot_scale: 0.04`

### 旋转轴锁定

`rotation_axes` 控制 SpaceMouse 能驱动哪些旋转轴，坐标系跟随
`rotation_frame`（默认 `tool`）。**XYZ 平移始终不受影响。**

| 取值 | 效果 |
|---|---|
| `z`（默认） | 只保留绕 Z 轴旋转，roll/pitch 锁死 |
| `xyz` / `all` | 完整 6-DOF |
| `xz` 等子集 | 只放开列出的轴 |
| `none` | 锁死全部旋转，只剩平移 |

被锁住的轴在缩放和姿态合成之前就被清零，因此两种 `action_mode`
（`delta_pose` / `joint`）行为一致；只拧被锁的轴不会触发接管，policy
动作照常透传。轴名写错会在包装环境时直接报错，不会静默放开或锁死。

默认锁住 roll/pitch 与下面的键盘基线一致（rx/ry 实测 unused，只有 rz
在动），插拔时也不容易把工件带歪。

## 📊 键盘基线（已实测）

`logs/collect_data/20260818-16:42:22`，4 episodes / 530 帧，键盘采集：

| 轴 | min | max | 取值个数 | 判定 |
|---|---|---|---|---|
| x | -0.200 | 0.200 | 3 | quantized |
| y | -0.200 | 0.200 | 3 | quantized |
| z | -0.200 | 0.200 | 3 | quantized |
| rx | 0.000 | 0.000 | 1 | **unused** |
| ry | 0.000 | 0.000 | 1 | **unused** |
| rz | -0.500 | 0.500 | 3 | quantized |

- 空闲帧（无运动指令）：**46.2%**
- 用到的轴：4/6，其中连续的：**0/6**
- 每个平移轴只有 `{-0.2, 0, +0.2}` 三个电平，rx/ry 全程为 0

这是换 SpaceMouse 想要改善的对象。SpaceMouse 采集后用下面的脚本对比，
不要凭手感判断 —— 稀疏性是可以直接量出来的。

> 注：baseline 的 `intervene_flag` 与「该帧是否有运动指令」一致率 99.2%
> （285 flag&moving / 241 noflag&idle，仅 4 帧 flag&idle），方向是对的，
> 按该标志位过滤训练帧不会反选。

## 🔍 验证数据质量

采集完成后，使用以下命令分析数据：

```bash
# 找到最新的采集目录
ls -lt RLinf_UR5E/logs/collect_data/

# 单个 run：逐轴统计 + 空闲帧比例
python toolkits/ur5e/analyze_action_quality.py logs/collect_data/<新的时间戳>

# 与键盘基线直接对比（推荐）
python toolkits/ur5e/analyze_action_quality.py \
    logs/collect_data/20260818-16:42:22 \
    logs/collect_data/<新的时间戳>
```

传入的路径可以是 run 目录，也可以是更深的 dataset 目录，脚本会自己往下找
`data/chunk-*/episode_*.parquet`。

**良好的指标**:
- ✅ 每轴取值个数 50+（判定为 `continuous`，而非 `quantized`）
- ✅ 空闲帧比例 < 20%
- ✅ rx/ry 不再是 `unused`（键盘基线下这两轴全程为 0）
- ✅ `mean|Δ|` 不为 0 且平滑变化，而非长时间不变后突跳

## 🐛 常见问题

### 1. SpaceMouse 无响应 / `Failed to open device`
见上面「1. 测试 SpaceMouse 连接」里的 hidraw + udev 步骤。要点：pyspacemouse 走
`/dev/hidraw*`，不是 `/dev/input/js0`，别在 joystick 和 `input` 组上绕。

### 2. 按钮有信号但夹爪不动
先确认按钮本身有没有信号：

```bash
python -c "
from rlinf.envs.realworld.common.spacemouse.spacemouse_expert import SpaceMouseExpert
import time
sm = SpaceMouseExpert()
for _ in range(200):
    _, b = sm.get_action()
    if any(b): print('buttons:', b)   # 左键 [1, 0]，右键 [0, 1]
    time.sleep(0.05)
"
```

有信号却不动作，几乎一定是**第 7 维取值落在死区里**。`UR5eEnv.step` 用对称死区判定夹爪：

| 第 7 维 `cmd` | 结果 |
|---|---|
| `>= +0.5` | 打开 |
| `<= -0.5` | 关闭 |
| 之间（含 `0.0`） | **保持当前状态**（不动） |

死区是有意设计的：采集主循环用全零占位动作 step，不该被误读成「关爪」。所以任何 teleop
wrapper 里关爪都必须发 **-1.0**，发 `0.0` 会静默失效 —— 按钮日志、`intervene_action`
全都正常，只有夹爪不动，很难从日志看出来。（键盘 wrapper 一直用 ±1.0，所以对照下来
显得只有 SpaceMouse 有问题。）

阈值由 `binary_gripper_threshold` 控制（默认 0.5），不要为了绕过这个问题去改它。

### 3. 动作还是很稀疏
- 增加 `pos_scale` 和 `rot_scale` 值
- 尝试更连续地移动 SpaceMouse（不要"点按"）
- 检查 `intervene_hold_s` 是否太小

### 4. 机械臂响应太快/太慢
- 调整 `pos_scale` 和 `rot_scale`
- 检查 `delta_smooth_alpha` 参数（在 env 配置中）

## 📈 下一步

1. **采集更多数据**: 建议至少 100+ episodes
2. **增加任务多样性**: 不同端口、不同起始位置
3. **数据增强**: 考虑镜像、时间伸缩等
4. **训练 VLA**: 使用 LeRobot 格式的数据

## 📝 保留键盘控制

如果需要切换回键盘控制，修改配置：

```yaml
env:
  eval:
    use_spacemouse: False
    use_keyboard: True
    keyboard_reward_wrapper: start_end  # 改回 start_end
```

键盘控制（WASD 等）和 SpaceMouse 控制不能同时启用。
