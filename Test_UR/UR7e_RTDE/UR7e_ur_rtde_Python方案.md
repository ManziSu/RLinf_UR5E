# UR7e 使用 ur_rtde 与 External Control 的 Python 接收与控制方案

## 1. 方案概述

推荐使用以下组合：

- Ubuntu 22.04 或 24.04
- Python 3.10 或 3.11
- Python `venv` 虚拟环境
- `ur_rtde` Python 库
- 开发阶段先用 URSim 验证，之后再连接 UR7e 真机
- 初期使用 `moveJ` 和 `moveL`
- 需要连续轨迹控制时，再使用 `servoJ`、`speedJ` 等实时接口

`ur_rtde` 的主要接口如下：

| 接口 | 用途 |
| --- | --- |
| `RTDEReceiveInterface` | 接收关节、TCP、速度、力和安全状态 |
| `RTDEControlInterface` | 执行 `moveJ`、`moveL`、`servoJ`、`speedJ` 等运动 |
| `RTDEIOInterface` | 控制数字量、模拟量和速度滑块 |

## 2. 创建 Python 虚拟环境

进入项目根目录：

```bash
cd /home/ym/workspace/RTDE
```

创建并激活虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install ur_rtde numpy
```

验证安装：

```bash
python -c "import rtde_control, rtde_receive, rtde_io; print('ur_rtde OK')"
```

保存依赖版本：

```bash
python -m pip freeze > requirements.txt
```

注意，安装包名称是 `ur_rtde`，Python 中的导入名称是：

```python
import rtde_control
import rtde_receive
import rtde_io
```

## 3. UR7e 网络设置

当前电脑通过网线连接 UR7e，并使用以下静态地址：

```text
控制电脑：192.168.29.11
UR7e：   192.168.29.10
子网掩码：255.255.255.0
```

检查网络连通性：

```bash
ping 192.168.29.10
```

检查 RTDE 和脚本端口：

```bash
nc -vz 192.168.29.10 30004
nc -vz 192.168.29.10 30002
```

连接真机前需要确认：

1. 机械臂已经启动并松开抱闸。
2. UR7e 已切换到 Remote Control 模式。
3. TCP、工具重量、重心和负载参数设置正确。
4. 没有其他程序同时占用 RTDE 控制接口或寄存器。
5. 初次调试时将示教器速度滑块调低。
6. 急停、安全区域和保护停止功能正常。
7. 机械臂及工具的整个扫掠空间内没有人员和障碍物。

## 4. 只读状态测试

建议先确认状态接收正常，再执行任何运动。

创建 `read_state.py`：

```python
import time

import rtde_receive


ROBOT_IP = "192.168.29.10"


def main():
    receiver = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

    try:
        while True:
            q = receiver.getActualQ()
            tcp_pose = receiver.getActualTCPPose()
            tcp_speed = receiver.getActualTCPSpeed()
            safety_mode = receiver.getSafetyMode()

            print(f"关节角(rad): {[round(value, 4) for value in q]}")
            print(f"TCP位姿:     {[round(value, 4) for value in tcp_pose]}")
            print(f"TCP速度:     {[round(value, 4) for value in tcp_speed]}")
            print(f"安全模式:    {safety_mode}")
            print()

            time.sleep(0.2)
    except KeyboardInterrupt:
        print("停止状态接收")
    finally:
        receiver.disconnect()


if __name__ == "__main__":
    main()
```

运行：

```bash
source .venv/bin/activate
python read_state.py
```

TCP 位姿格式为：

```text
[x, y, z, rx, ry, rz]
```

- `x`、`y`、`z` 的单位是米。
- `rx`、`ry`、`rz` 是旋转向量，单位是弧度。
- 关节位置的单位也是弧度。

## 5. 10° 关节运动测试

首次运动从当前位置出发，让基座关节偏移 10°。10° 会使末端产生明显位移，必须检查整条机械臂及工具的扫掠空间。

创建 `move_joint_10deg.py`：

```python
import math

import rtde_control
import rtde_receive


ROBOT_IP = "192.168.29.10"
RTDE_FREQUENCY = 500.0
JOINT_SPEED = 0.15          # rad/s，约为 8.6°/s
JOINT_ACCELERATION = 0.20   # rad/s²
TEST_OFFSET = math.radians(10.0)


def main():
    receiver = None
    controller = None

    try:
        receiver = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        controller = rtde_control.RTDEControlInterface(
            ROBOT_IP,
            RTDE_FREQUENCY,
            rtde_control.RTDEControlInterface.FLAG_USE_EXT_UR_CAP,
        )

        if not receiver.isConnected() or not controller.isConnected():
            raise RuntimeError("UR7e 连接失败")

        initial_q = receiver.getActualQ()
        target_q = initial_q.copy()

        # 基座关节从当前位置正向偏移 10°
        target_q[0] += TEST_OFFSET

        print("当前关节位置:", initial_q)
        print("目标关节位置:", target_q)
        input("确认扫掠空间安全后，按 Enter 开始移动...")

        success = controller.moveJ(
            target_q,
            JOINT_SPEED,
            JOINT_ACCELERATION,
        )

        if not success:
            raise RuntimeError("moveJ 执行失败")

        print("关节运动完成")

    except KeyboardInterrupt:
        if controller is not None:
            controller.stopJ(0.5)
        print("已请求停止关节运动")
    finally:
        if controller is not None:
            try:
                controller.stopScript()
            except Exception:
                pass
            controller.disconnect()

        if receiver is not None:
            receiver.disconnect()


if __name__ == "__main__":
    main()
```

运行：

```bash
source .venv/bin/activate
python move_joint_10deg.py
```

## 6. 20 mm 直线运动测试

完成关节运动测试后，可以让 TCP 沿机器人基坐标系 Z 轴向上移动 20 mm。

创建 `move_tcp_20mm.py`：

```python
import rtde_control
import rtde_receive


ROBOT_IP = "192.168.29.10"
RTDE_FREQUENCY = 500.0
LINEAR_DISTANCE = 0.020      # 20 mm
LINEAR_SPEED = 0.030         # 30 mm/s
LINEAR_ACCELERATION = 0.050  # 50 mm/s²


def main():
    receiver = None
    controller = None

    try:
        receiver = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        controller = rtde_control.RTDEControlInterface(
            ROBOT_IP,
            RTDE_FREQUENCY,
            rtde_control.RTDEControlInterface.FLAG_USE_EXT_UR_CAP,
        )

        if not receiver.isConnected() or not controller.isConnected():
            raise RuntimeError("UR7e 连接失败")

        initial_pose = receiver.getActualTCPPose()
        target_pose = initial_pose.copy()

        # 沿机器人基坐标系 Z 轴向上移动 20 mm
        target_pose[2] += LINEAR_DISTANCE

        print("当前 TCP 位姿:", initial_pose)
        print("目标 TCP 位姿:", target_pose)
        input("确认运动路径安全后，按 Enter 开始移动...")

        success = controller.moveL(
            target_pose,
            LINEAR_SPEED,
            LINEAR_ACCELERATION,
        )

        if not success:
            raise RuntimeError("moveL 执行失败")

        print("直线运动完成")

    except KeyboardInterrupt:
        if controller is not None:
            controller.stopL(0.5)
        print("已请求停止直线运动")
    finally:
        if controller is not None:
            try:
                controller.stopScript()
            except Exception:
                pass
            controller.disconnect()

        if receiver is not None:
            receiver.disconnect()


if __name__ == "__main__":
    main()
```

运行：

```bash
source .venv/bin/activate
python move_tcp_20mm.py
```

这里修改的是基坐标系的 Z 坐标，不一定等于沿工具自身 Z 轴运动。沿工具坐标系移动时需要进行位姿变换，不能直接修改 `target_pose[2]`。

## 7. 后续开发顺序

建议按照以下顺序推进：

1. 验证只读状态接收。
2. 验证当前位置附近的 10° 低速 `moveJ`。
3. 验证向上的 20 mm 低速 `moveL`。
4. 增加关节上下限、工作空间和安全状态检查。
5. 增加断线检测、异常处理和停止逻辑。
6. 增加路径点、IO 或夹爪控制。
7. 最后再实现 `servoJ`、`speedJ` 或视觉闭环控制。

点到点运动通常使用 `moveJ` 和 `moveL` 即可。只有使用 `servoJ`、`speedJ` 或接近 500 Hz 的闭环控制时，才需要进一步考虑实时内核、固定周期控制线程和周期抖动监测。

不要让多个线程同时调用同一个 `RTDEControlInterface` 对象。如果系统需要多线程，建议由单独的运动控制线程持有控制对象，其他线程通过线程安全队列向它发送命令。

## 8. 参考资料

- [ur_rtde 安装文档](https://sdurobotics.gitlab.io/ur_rtde/installation/installation.html)
- [ur_rtde 官方示例](https://sdurobotics.gitlab.io/ur_rtde/examples/examples.html)
- [ur_rtde 接口介绍](https://sdurobotics.gitlab.io/ur_rtde/introduction/introduction.html)
- [ur_rtde API 文档](https://sdurobotics.gitlab.io/ur_rtde/api/api.html)
- [Universal Robots TCP/IP 接口说明](https://www.universal-robots.com/articles/ur/interface-communication/remote-control-via-tcpip/)
