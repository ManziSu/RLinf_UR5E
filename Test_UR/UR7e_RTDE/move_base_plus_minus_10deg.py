import math

import rtde_control
import rtde_io
import rtde_receive


ROBOT_IP = "192.168.29.10"
RTDE_FREQUENCY = 500.0
SPEED_SLIDER = 0.20
JOINT_SPEED = 0.50         # rad/s，实际速度还会受 20% 速度滑块限制
JOINT_ACCELERATION = 0.50  # rad/s²
ANGLE_OFFSET = math.radians(10.0)


def confirm(message):
    answer = input(f"{message}\n输入 YES 后按 Enter 继续：").strip()
    if answer != "YES":
        raise KeyboardInterrupt


def main():
    receiver = None
    io = None
    controller = None

    try:
        receiver = rtde_receive.RTDEReceiveInterface(
            ROBOT_IP,
            RTDE_FREQUENCY,
        )
        io = rtde_io.RTDEIOInterface(ROBOT_IP)
        controller = rtde_control.RTDEControlInterface(
            ROBOT_IP,
            RTDE_FREQUENCY,
            rtde_control.RTDEControlInterface.FLAG_USE_EXT_UR_CAP,
        )

        if not receiver.isConnected():
            raise RuntimeError("UR7e 状态接收连接失败")
        if not io.isConnected():
            raise RuntimeError("UR7e IO 连接失败")
        if not controller.isConnected():
            raise RuntimeError("UR7e External Control 连接失败")

        if not io.setSpeedSlider(SPEED_SLIDER):
            raise RuntimeError("无法将速度滑块设置为 20%")

        initial_q = receiver.getActualQ()
        positive_q = initial_q.copy()
        negative_q = initial_q.copy()

        positive_q[0] += ANGLE_OFFSET
        negative_q[0] -= ANGLE_OFFSET

        print(f"速度滑块已设置为：{SPEED_SLIDER:.0%}")
        print(f"基座一轴初始角度：{math.degrees(initial_q[0]):.3f}°")
        print(f"正向目标角度：    {math.degrees(positive_q[0]):.3f}°")
        print(f"负向目标角度：    {math.degrees(negative_q[0]):.3f}°")

        confirm("确认完整扫掠空间安全，准备运动到初始位置的 +10°。")
        if not controller.moveJ(
            positive_q,
            JOINT_SPEED,
            JOINT_ACCELERATION,
        ):
            raise RuntimeError("运动到 +10° 失败")

        confirm("确认完整扫掠空间安全，准备从 +10° 运动到初始位置的 -10°。")
        if not controller.moveJ(
            negative_q,
            JOINT_SPEED,
            JOINT_ACCELERATION,
        ):
            raise RuntimeError("运动到 -10° 失败")

        confirm("确认完整扫掠空间安全，准备回到程序启动时的位置。")
        if not controller.moveJ(
            initial_q,
            JOINT_SPEED,
            JOINT_ACCELERATION,
        ):
            raise RuntimeError("返回初始位置失败")

        print("运动完成：+10° → -10° → 初始位置")

    except KeyboardInterrupt:
        if controller is not None:
            try:
                controller.stopJ(0.5)
            except Exception:
                pass
        print("操作已取消或已请求停止")
    finally:
        if controller is not None:
            try:
                controller.stopScript()
            except Exception:
                pass
            controller.disconnect()

        if io is not None:
            io.disconnect()

        if receiver is not None:
            receiver.disconnect()


if __name__ == "__main__":
    main()
