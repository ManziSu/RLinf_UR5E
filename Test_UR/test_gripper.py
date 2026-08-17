#!/usr/bin/env python3
"""
Robotiq 夹爪控制测试脚本
Test script for Robotiq gripper control (via UR URCap socket, port 63352)

依赖: UR7e_RTDE/robotiq_gripper.py
Dependency: UR7e_RTDE/robotiq_gripper.py

前提: 机器人已安装 Robotiq URCap，且夹爪已在示教器中被识别
Prerequisite: Robot has the Robotiq URCap installed and the gripper is
recognized on the teach pendant.
"""
import os
import sys
import time

# UR7e_RTDE 目录下没有 __init__.py，不是一个包，需要手动加入搜索路径
# UR7e_RTDE has no __init__.py (not a package), so add it to sys.path manually
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "UR7e_RTDE")
)
from robotiq_gripper import RobotiqGripper  # noqa: E402

ROBOT_IP = "192.168.15.1"  # 机械臂/URCap IP，请根据实际情况修改
GRIPPER_PORT = 63352  # Robotiq URCap 固定 socket 端口

DEFAULT_SPEED = 128  # 0-255
DEFAULT_FORCE = 100  # 0-255


def connect_gripper(ip: str = ROBOT_IP, port: int = GRIPPER_PORT) -> RobotiqGripper:
    """连接夹爪，不做激活/标定。 Connect only, no activation/calibration."""
    print(f"\n正在连接夹爪 @ {ip}:{port}...")
    print(f"Connecting to gripper @ {ip}:{port}...")
    gripper = RobotiqGripper()
    gripper.connect(ip, port)
    print("✓ 连接成功 / Connected")
    return gripper


def print_status(gripper: RobotiqGripper) -> None:
    """打印夹爪当前状态。 Print current gripper status."""
    pos = gripper._get_var(gripper.POS)
    sta = gripper._get_var(gripper.STA)
    obj = gripper._get_var(gripper.OBJ)
    flt = gripper._get_var(gripper.FLT)

    print("\n当前夹爪状态 / Current gripper status:")
    print(f"  POS (位置 0=开..255=闭): {pos}")
    print(f"  STA (状态): {sta}  ({RobotiqGripper.GripperStatus(sta).name})")
    print(f"  OBJ (物体检测): {obj}  ({RobotiqGripper.ObjectStatus(obj).name})")
    print(f"  FLT (故障码, 0=正常): {flt}")
    print(f"  标定范围 [{gripper.get_min_position()}, {gripper.get_max_position()}]")


def describe_move_result(status) -> str:
    """把 ObjectStatus 翻译成人话。 Translate ObjectStatus into a readable line."""
    mapping = {
        RobotiqGripper.ObjectStatus.AT_DEST: "到达目标位置，未夹到物体 / reached target, no object",
        RobotiqGripper.ObjectStatus.STOPPED_OUTER_OBJECT: "外抓检测到物体（抓取成功）/ grasped (outer)",
        RobotiqGripper.ObjectStatus.STOPPED_INNER_OBJECT: "内撑检测到物体（抓取成功）/ grasped (inner)",
        RobotiqGripper.ObjectStatus.MOVING: "运动中 / still moving",
    }
    return mapping.get(status, str(status))


def do_activate(gripper: RobotiqGripper) -> bool:
    """激活并自动标定（会实际全开全闭一次）。 Activate + auto-calibrate (moves the gripper)."""
    print("\n警告: 激活将执行自动标定，夹爪会实际全开、全闭各一次！")
    print("WARNING: Activation runs auto-calibration - the gripper will fully")
    print("open and close for real. Make sure nothing is inside it.")
    if input("确认继续? / Continue? (y/n): ").strip().lower() != "y":
        print("已取消 / Cancelled")
        return False

    print("\n激活并标定中... / Activating and calibrating...")
    gripper.activate(auto_calibrate=True)
    print("✓ 激活完成 / Activated")
    print_status(gripper)
    return True


def do_move(gripper: RobotiqGripper, position: int, label: str) -> None:
    """移动到指定位置并阻塞等待结果。 Move to a position and wait for completion."""
    print(f"\n{label} (POS={position})...")
    pos, status = gripper.move_and_wait_for_pos(position, DEFAULT_SPEED, DEFAULT_FORCE)
    print(f"✓ 完成，实际位置={pos}，{describe_move_result(status)}")


def do_custom_move(gripper: RobotiqGripper) -> None:
    """自定义位置/速度/力移动。 Custom position/speed/force move."""
    try:
        position = int(input(f"目标位置 POS [{gripper.get_min_position()}-{gripper.get_max_position()}]: ").strip())
        speed = int(input(f"速度 SPE [0-255, 默认{DEFAULT_SPEED}]: ").strip() or DEFAULT_SPEED)
        force = int(input(f"力 FOR [0-255, 默认{DEFAULT_FORCE}]: ").strip() or DEFAULT_FORCE)
    except ValueError:
        print("输入无效，取消 / Invalid input, cancelled")
        return

    print(f"\n移动中... POS={position}, SPE={speed}, FOR={force}")
    pos, status = gripper.move_and_wait_for_pos(position, speed, force)
    print(f"✓ 完成，实际位置={pos}，{describe_move_result(status)}")


def do_cycle_test(gripper: RobotiqGripper) -> None:
    """全开-全闭循环测试。 Open/close cycle test."""
    try:
        n = int(input("循环次数 / Number of cycles [默认 3]: ").strip() or 3)
    except ValueError:
        print("输入无效，取消 / Invalid input, cancelled")
        return

    for i in range(1, n + 1):
        print(f"\n--- 第 {i}/{n} 次循环 / Cycle {i}/{n} ---")
        do_move(gripper, gripper.get_closed_position(), "闭合 / Closing")
        time.sleep(0.3)
        do_move(gripper, gripper.get_open_position(), "打开 / Opening")
        time.sleep(0.3)
    print("\n✓ 循环测试完成 / Cycle test completed")


def print_menu() -> None:
    print("\n" + "=" * 60)
    print("测试选项 / Test Options:")
    print("=" * 60)
    print("1. 激活并标定夹爪（首次使用必须先做）")
    print("   Activate + auto-calibrate (required on first use)")
    print("2. 完全打开 / Open fully")
    print("3. 完全闭合 / Close fully")
    print("4. 自定义位置移动 / Custom position move")
    print("5. 查看当前状态 / Show current status")
    print("6. 开合循环测试 / Open-close cycle test")
    print("q. 退出并断开连接 / Quit and disconnect")
    print("=" * 60)


def main() -> None:
    print("\n" + "=" * 60)
    print("Robotiq 夹爪控制测试脚本")
    print("Robotiq Gripper Control Test Script")
    print("=" * 60)
    print("\n注意事项 / Important Notes:")
    print(f"1. 目标地址为 {ROBOT_IP}:{GRIPPER_PORT}，如不同请修改脚本中的 ROBOT_IP")
    print("   Modify ROBOT_IP in the script if your robot/URCap address differs")
    print("2. 请确保机器人已安装 Robotiq URCap 且夹爪已被识别")
    print("   Ensure the Robotiq URCap is installed and the gripper is recognized")
    print("3. 首次连接请先执行选项 1 激活夹爪")
    print("   Run option 1 to activate the gripper before anything else")

    gripper = None
    activated = False
    try:
        gripper = connect_gripper()

        # 上一次会话可能已经激活过，此时无需重新标定
        # The gripper may already be active from a previous session
        if gripper.is_active():
            activated = True
            print("夹爪已处于激活状态，可直接使用（标定范围为默认 0-255）")
            print("Gripper is already active - usable directly (range defaults to 0-255)")
        print_status(gripper)

        while True:
            print_menu()
            choice = input("\n请选择 / Choose (1-6/q): ").strip().lower()

            if choice == "1":
                activated = do_activate(gripper)
            elif choice == "5":
                # 只读，不需要激活 / read-only, no activation required
                print_status(gripper)
            elif choice in ("2", "3", "4", "6") and not activated:
                print("\n请先执行选项 1 激活夹爪 / Please activate the gripper first (option 1)")
            elif choice == "2":
                do_move(gripper, gripper.get_open_position(), "打开 / Opening")
            elif choice == "3":
                do_move(gripper, gripper.get_closed_position(), "闭合 / Closing")
            elif choice == "4":
                do_custom_move(gripper)
            elif choice == "6":
                do_cycle_test(gripper)
            elif choice == "q":
                break
            else:
                print("无效选择 / Invalid choice")

    except ConnectionRefusedError:
        print(f"\n× 连接被拒绝，请确认机器人已开机、URCap 已安装且地址正确 ({ROBOT_IP}:{GRIPPER_PORT})")
        print("× Connection refused - check the robot is on, the URCap is")
        print("  installed, and the address is correct")
    except KeyboardInterrupt:
        print("\n\n用户中断 / User interrupted")
    except Exception as e:
        print(f"\n× 错误: {e}")
        print(f"× Error: {e}")
    finally:
        if gripper is not None and gripper.socket is not None:
            gripper.disconnect()
            print("\n✓ 已断开连接 / Disconnected")


if __name__ == "__main__":
    main()
