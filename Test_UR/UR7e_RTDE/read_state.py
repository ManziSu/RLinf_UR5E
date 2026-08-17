import time

import rtde_receive
import numpy as np

ROBOT_IP = "192.168.15.1"


def main():
    receiver = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

    try:
        while True:
            q = receiver.getActualQ()
            tcp_pose = receiver.getActualTCPPose()
            tcp_speed = receiver.getActualTCPSpeed()
            safety_mode = receiver.getSafetyMode()

            print(f"关节角(rad): {[round(np.rad2deg(value), 4) for value in q]}")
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
