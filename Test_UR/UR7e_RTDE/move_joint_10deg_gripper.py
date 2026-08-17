import math

import rtde_control
import rtde_receive


from robotiq_gripper import gripper





ROBOT_IP = "192.168.15.1"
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
