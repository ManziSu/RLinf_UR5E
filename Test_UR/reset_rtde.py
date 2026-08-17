#!/usr/bin/env python3
"""
清理机器人端残留的 RTDE 控制脚本，并验证控制接口能否重新连上。
Clear a stranded ur_rtde control script on the robot and verify reconnection.

用途 / Purpose:
  上一次运行被 Ctrl-C 或异常打断时，ur_rtde 上传到机器人的控制脚本不会被撤下，
  会一直占用 RTDE 输入寄存器，导致下次连接报:
      "One of the RTDE input registers are already in use!"
  本脚本通过 Dashboard 接口 (端口 29999) 远程停止该程序，等价于在示教器上按 Stop。

  A run killed by Ctrl-C leaves the uploaded control script running on the robot,
  holding the RTDE input registers. This stops it remotely via the Dashboard
  interface (port 29999) - the equivalent of pressing Stop on the teach pendant.

注意 / Note:
  stop() 会停止机器人上正在运行的程序。请先确认机械臂处于静止、安全状态。
  stop() halts the program running on the robot. Make sure the arm is idle first.
"""
import sys
import time

ROBOT_IP = "192.168.15.1"  # 与 test_ur5e_control.py 保持一致 / keep in sync


def clear_stranded_script(ip: str) -> bool:
    """通过 Dashboard 停止残留程序。 Stop the leftover program via Dashboard."""
    try:
        import dashboard_client
    except ImportError:
        print("× 找不到 dashboard_client（随 ur_rtde 一起安装）")
        print("× dashboard_client not found (ships with ur_rtde)")
        return False

    db = dashboard_client.DashboardClient(ip)
    try:
        print(f"连接 Dashboard @ {ip}:29999 ...")
        db.connect()
        print("✓ 已连接 / Connected")

        print(f"  机器人模式 / robot mode : {db.robotmode()}")
        print(f"  已加载程序 / program    : {db.getLoadedProgram()}")
        print(f"  正在运行 / running      : {db.running()}")

        if db.running():
            print("\n检测到程序正在运行，正在停止... / Program running, stopping...")
            db.stop()
            time.sleep(1.0)
            print(f"✓ 已停止，running={db.running()}")
        else:
            print("\n机器人上没有正在运行的程序 / No program running.")
            print("  若仍然报寄存器占用，说明占用来自现场总线")
            print("  (EtherNet/IP / PROFINET / MODBUS)，需在示教器")
            print("  Installation -> Fieldbus 中关闭。")
        return True

    except Exception as e:
        print(f"× Dashboard 操作失败 / Dashboard operation failed: {e}")
        return False
    finally:
        try:
            db.disconnect()
        except Exception:
            pass


def verify_control_connect(ip: str) -> bool:
    """只测 RTDEControlInterface，不涉及夹爪，用于隔离问题。
    Test RTDEControlInterface alone (no gripper) to isolate the fault."""
    try:
        import rtde_control
    except ImportError:
        print("× 找不到 rtde_control / rtde_control not found")
        return False

    rtde_c = None
    try:
        print(f"\n验证控制接口连接 @ {ip} ... / Verifying control interface ...")
        rtde_c = rtde_control.RTDEControlInterface(ip)
        print("✓ 控制接口连接成功，寄存器已可用")
        print("✓ Control interface connected - registers are free")
        return True
    except Exception as e:
        print(f"× 仍然连接失败 / Still failing: {e}")
        return False
    finally:
        # 本脚本自己也必须干净退出，否则又留下一个残留脚本
        # This script must also exit cleanly or it strands a script itself.
        if rtde_c is not None:
            try:
                rtde_c.stopScript()
            except Exception:
                pass
            try:
                rtde_c.disconnect()
            except Exception:
                pass
            print("已释放 / Released")


def main() -> int:
    ip = sys.argv[1] if len(sys.argv) > 1 else ROBOT_IP
    print("=" * 60)
    print("RTDE 寄存器占用清理 / RTDE register cleanup")
    print("=" * 60)

    clear_stranded_script(ip)
    ok = verify_control_connect(ip)

    if not ok:
        print("\n下一步排查 / Next steps:")
        print("  1. 示教器 Installation -> Fieldbus: 关闭 EtherNet/IP、PROFINET、MODBUS")
        print("  2. 仍不行则重启控制器 (电源菜单 -> Restart)，一定能清掉残留寄存器")
        print("  3. 若关掉总线后正常，怀疑 Robotiq URCap 注册了 MODBUS 单元，可临时禁用验证")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n用户中断 / Interrupted")
        sys.exit(130)
