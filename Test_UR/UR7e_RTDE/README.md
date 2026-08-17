# UR7e ur_rtde External Control Python 示例

本项目演示如何使用 Python、[`ur_rtde`](https://sdurobotics.gitlab.io/ur_rtde/) 和 External Control URCap 接收 UR7e 状态，并执行基础的关节和直线运动。

当前示例包含：

- 实时读取关节位置、TCP 位姿、TCP 速度和安全模式
- 基座关节从当前位置正向移动 10°
- TCP 沿机器人基坐标系 Z 轴向上移动 20 mm

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `read_state.py` | 读取并打印 UR7e 状态 |
| `move_joint_10deg.py` | 基座关节正向移动 10° |
| `move_base_plus_minus_10deg.py` | 基座一轴依次运动到 +10°、-10°，再返回初始位置 |
| `move_tcp_20mm.py` | TCP 沿基坐标系 Z 轴向上移动 20 mm |
| `requirements.txt` | Python 依赖 |
| `UR7e_ur_rtde_Python方案.md` | 完整设计与操作方案 |

## 运行环境

推荐环境：

- Ubuntu 22.04 或 24.04
- Python 3.10 或 3.11
- UR7e，PolyScope 5.22.0
- External Control URCap 1.0.5
- `ur_rtde==1.6.3`

## 创建 Python 虚拟环境

进入项目目录：

```bash
cd /home/ym/workspace/RTDE
```

创建虚拟环境：

```bash
python3 -m venv .venv
```

激活虚拟环境：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

验证 `ur_rtde`：

```bash
python -c "import rtde_control, rtde_receive, rtde_io; print('ur_rtde OK')"
```

退出虚拟环境：

```bash
deactivate
```

## 网络配置

示例程序使用以下机器人地址：

```text
192.168.29.10
```

推荐的静态网络配置：

```text
控制电脑：192.168.29.11
UR7e：   192.168.29.10
子网掩码：255.255.255.0
```

测试网络连接：

```bash
ping 192.168.29.10
```

测试 RTDE 和脚本端口：

```bash
nc -vz 192.168.29.10 30004
nc -vz 192.168.29.10 30002
```

如果实际机器人使用其他 IP，请修改三个 Python 文件中的：

```python
ROBOT_IP = "192.168.29.10"
```

## UR7e 与 External Control 准备

连接真机前确认：

1. 机器人已经启动并松开抱闸。
2. UR7e 已切换到 Remote Control 模式。
3. External Control 安装页面中的 Host IP 是电脑地址 `192.168.29.11`，端口是 `50002`。
4. TCP、工具重量、重心和负载参数设置正确。
5. 没有其他程序占用 RTDE 控制接口或相关寄存器。
6. 示教器速度滑块已调低。
7. 急停和保护停止功能正常。
8. 机械臂及工具的整个扫掠空间内没有人员和障碍物。

首次使用时，建议先在 URSim 中验证。

## 使用顺序

必须先验证状态读取，再运行运动示例。

### 1. 读取机器人状态

```bash
source .venv/bin/activate
python read_state.py
```

程序会每 0.2 秒输出：

- 六个关节的实际角度
- TCP 实际位姿
- TCP 实际速度
- 当前安全模式

按 `Ctrl+C` 退出。

TCP 位姿格式为：

```text
[x, y, z, rx, ry, rz]
```

- `x`、`y`、`z` 的单位是米。
- `rx`、`ry`、`rz` 是旋转向量，单位是弧度。
- 关节位置的单位是弧度。

### 2. 基座关节移动 10°

```bash
python move_joint_10deg.py
```

运动参数：

```text
运动关节：基座关节
运动方向：当前位置正方向
运动角度：10°
速度：    0.15 rad/s
加速度：  0.20 rad/s²
```

程序会先显示当前位置和目标位置。确认机械臂及工具的整个扫掠空间安全后，按 Enter 开始运动。

10° 的基座关节运动可能使末端产生明显位移。检查范围不能只关注末端目标位置，还需要检查机械臂连杆、线缆和工具经过的完整区域。

### 3. TCP 向上移动 20 mm

```bash
python move_tcp_20mm.py
```

运动参数：

```text
参考坐标系：机器人基坐标系
运动方向：  Z 轴正方向
运动距离：  20 mm
速度：      30 mm/s
加速度：    50 mm/s²
```

程序会先显示当前 TCP 位姿和目标 TCP 位姿。确认路径安全后，按 Enter 开始运动。

这里的“向上”指机器人基坐标系 Z 轴正方向，不一定是工具自身的 Z 轴方向。沿工具坐标系运动需要进行位姿变换。

## 安全说明

这些程序会直接控制真实机器人运动。运行人员需要自行确认运动路径、工作空间和安全配置。

- 首次运行时保持较低的示教器速度滑块。
- 操作人员应能够立即接触急停装置。
- 不要在人员进入机器人工作区域时运行运动脚本。
- 不要未经验证就增大速度、加速度、角度或距离。
- 不要同时运行多个控制程序。
- 不要让多个线程同时调用同一个 `RTDEControlInterface`。
- 发生异常时，优先使用示教器停止或急停。

## 常见问题

### 无法导入模块

确认虚拟环境已经激活：

```bash
source .venv/bin/activate
which python
python -m pip show ur_rtde
```

安装包名称是 `ur_rtde`，但代码中的模块名称是：

```python
import rtde_control
import rtde_receive
import rtde_io
```

### 无法连接机器人

依次检查：

```bash
ping 192.168.29.10
nc -vz 192.168.29.10 30004
nc -vz 192.168.29.10 30002
```

同时确认：

- 电脑和机器人处于同一子网
- UR7e 已经启动
- UR7e 处于 Remote Control 模式
- 防火墙没有拦截连接
- 没有其他 RTDE 控制程序正在运行

### 机器人可以读取，但不能移动

重点检查：

- 机器人是否处于 Remote Control 模式
- 抱闸是否已经释放
- 是否存在安全停止或保护停止
- 当前机器人程序是否占用控制权
- TCP 和负载配置是否有效

## 参考资料

- [ur_rtde 官方文档](https://sdurobotics.gitlab.io/ur_rtde/)
- [ur_rtde 安装说明](https://sdurobotics.gitlab.io/ur_rtde/installation/installation.html)
- [ur_rtde 示例](https://sdurobotics.gitlab.io/ur_rtde/examples/examples.html)
- [ur_rtde API](https://sdurobotics.gitlab.io/ur_rtde/api/api.html)
- [Universal Robots TCP/IP 接口说明](https://www.universal-robots.com/articles/ur/interface-communication/remote-control-via-tcpip/)
