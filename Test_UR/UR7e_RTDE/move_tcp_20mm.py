import rtde_control
import rtde_receive


ROBOT_IP = "192.168.15.1"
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
