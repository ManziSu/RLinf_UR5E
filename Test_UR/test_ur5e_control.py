#!/usr/bin/env python3
"""
UR5E 机械臂控制测试脚本
Test script for UR5E robot arm control

依赖: ur_rtde 或 python-urx
Dependencies: ur_rtde or python-urx
"""
import os
import sys
import time
import numpy as np
import threading
from pynput import keyboard

# Robotiq 夹爪控制（可选依赖，连接/激活方式与 test_gripper.py 一致）
# Optional Robotiq gripper support (same connect/activate approach as test_gripper.py).
# UR7e_RTDE 目录下没有 __init__.py，不是一个包，需要手动加入搜索路径
# UR7e_RTDE has no __init__.py (not a package), so add it to sys.path manually.
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "UR7e_RTDE")
)
try:
    from robotiq_gripper import RobotiqGripper  # noqa: E402
except ImportError:
    RobotiqGripper = None

GRIPPER_PORT = 63352  # Robotiq URCap 固定 socket 端口
DEFAULT_GRIPPER_SPEED = 128  # 0-255
DEFAULT_GRIPPER_FORCE = 100  # 0-255


class KeyboardTCPController:
    """键盘控制TCP位姿的类 - 使用 speedL 实现连续运动"""
    def __init__(self, rtde_c, rtde_r, gripper=None):
        self.rtde_c = rtde_c
        self.rtde_r = rtde_r
        self.running = False
        self.listener = None

        # 速度档位 (米/秒 和 弧度/秒)
        self.linear_speed = 0.05   # 50mm/s
        self.angular_speed = 0.2   # ~11.5°/s

        # 加速度
        self.acceleration = 0.5

        # speedL 超时保护 (秒) - 必须高频重发，否则机器人自动停止
        self.speed_timeout = 0.1

        # 当前按键状态
        self.active_keys = set()
        self.lock = threading.Lock()

        # 控制线程
        self.control_thread = None
        self.control_running = False

        # 夹爪 (已激活的 RobotiqGripper 实例；None 则禁用夹爪控制)
        self.gripper = gripper
        self.gripper_closed = False  # 开合状态，G 键切换
        self.gripper_lock = threading.Lock()
        self.gripper_busy = False  # 防止上一条移动指令还没发完就重入

    def print_controls(self):
        """打印控制说明"""
        print("\n" + "=" * 60)
        print("键盘控制TCP位姿 / Keyboard TCP Control (speedL mode)")
        print("=" * 60)
        print("\n位置控制 / Position Control:")
        print("  W/S: Y轴 前/后 (Forward/Backward)")
        print("  A/D: X轴 左/右 (Left/Right)")
        print("  Q/E: Z轴 上/下 (Up/Down)")
        print("\n姿态控制 / Orientation Control:")
        print("  I/K: 绕X轴旋转 (Pitch: Nose up/down)")
        print("  J/L: 绕Y轴旋转 (Yaw: Turn left/right)")
        print("  U/O: 绕Z轴旋转 (Roll: Tilt left/right)")
        print("\n夹爪控制 / Gripper Control:")
        if self.gripper is not None:
            print("  G: 切换开合 (Toggle open/close)")
        else:
            print("  G: 未连接夹爪，无效 (No gripper connected, disabled)")
        print("\n速度调整 / Speed Adjustment:")
        print("  +: 增加速度 (Increase speed)")
        print("  -: 减小速度 (Decrease speed)")
        print("\n其他 / Others:")
        print("  B: 退出控制模式 (Exit control mode)")
        print("  ESC: 退出控制模式 (Exit control mode)")
        print("=" * 60)
        print(f"\n当前线速度: {self.linear_speed*1000:.1f}mm/s")
        print(f"当前角速度: {np.degrees(self.angular_speed):.1f}°/s")
        print("\n长按按键连续运动，松开即停... / Hold keys for continuous motion...")
        print("注意: 程序崩溃时机器人会在 {:.1f}s 后自动停止".format(self.speed_timeout))

    def on_press(self, key):
        """按键按下事件"""
        try:
            if hasattr(key, 'char') and key.char:
                char = key.char.lower()

                with self.lock:
                    # 速度调整
                    if char == '+' or char == '=':
                        self.linear_speed = min(0.25, self.linear_speed * 1.5)
                        self.angular_speed = min(0.5, self.angular_speed * 1.5)
                        print(f"\n速度增加: 线速度={self.linear_speed*1000:.1f}mm/s, 角速度={np.degrees(self.angular_speed):.1f}°/s")
                        return
                    elif char == '-' or char == '_':
                        self.linear_speed = max(0.01, self.linear_speed / 1.5)
                        self.angular_speed = max(0.05, self.angular_speed / 1.5)
                        print(f"\n速度减小: 线速度={self.linear_speed*1000:.1f}mm/s, 角速度={np.degrees(self.angular_speed):.1f}°/s")
                        return

                    # 添加到活动按键
                    if char in 'wasdqeiukjlo':
                        if char not in self.active_keys:
                            self.active_keys.add(char)
                            print(f"→ {char.upper()}", end=" ", flush=True)
                        return

                    # 夹爪切换（单次触发，不是按住状态）
                    if char == 'g':
                        self.toggle_gripper()
                        return

                    # B键退出
                    if char == 'b':
                        print("\n退出控制模式... / Exiting control mode...")
                        self.running = False
                        return False

        except AttributeError:
            # ESC键退出
            if key == keyboard.Key.esc:
                print("\n退出控制模式... / Exiting control mode...")
                self.running = False
                return False

    def on_release(self, key):
        """按键释放事件"""
        try:
            if hasattr(key, 'char') and key.char:
                char = key.char.lower()
                with self.lock:
                    if char in self.active_keys:
                        self.active_keys.discard(char)
                        print(f"← {char.upper()}", end=" ", flush=True)
        except AttributeError:
            pass

    def toggle_gripper(self):
        """切换夹爪开合状态（非阻塞，独立线程发送指令）"""
        if self.gripper is None:
            return

        with self.gripper_lock:
            if self.gripper_busy:
                return  # 上一条移动指令还没发完，忽略本次按键
            self.gripper_busy = True
            target_closed = not self.gripper_closed

        def _move():
            try:
                position = (
                    self.gripper.get_closed_position()
                    if target_closed
                    else self.gripper.get_open_position()
                )
                label = "闭合 / Closing" if target_closed else "打开 / Opening"
                print(f"\n夹爪{label} (POS={position})...")
                self.gripper.move(position, DEFAULT_GRIPPER_SPEED, DEFAULT_GRIPPER_FORCE)
                with self.gripper_lock:
                    self.gripper_closed = target_closed
                    self.gripper_busy = False
            except Exception as e:
                print(f"\n× 夹爪控制失败: {e}")
                with self.gripper_lock:
                    self.gripper_busy = False

        threading.Thread(target=_move, daemon=True).start()

    def compute_velocity(self):
        """根据当前按键计算速度向量"""
        velocity = np.zeros(6, dtype=np.float64)

        with self.lock:
            keys = self.active_keys.copy()

        # 位置速度
        if 'w' in keys:
            velocity[1] += self.linear_speed  # Y+
        if 's' in keys:
            velocity[1] -= self.linear_speed  # Y-
        if 'a' in keys:
            velocity[0] -= self.linear_speed  # X-
        if 'd' in keys:
            velocity[0] += self.linear_speed  # X+
        if 'q' in keys:
            velocity[2] += self.linear_speed  # Z+
        if 'e' in keys:
            velocity[2] -= self.linear_speed  # Z-

        # 姿态速度
        if 'i' in keys:
            velocity[3] += self.angular_speed  # Rx+
        if 'k' in keys:
            velocity[3] -= self.angular_speed  # Rx-
        if 'j' in keys:
            velocity[4] -= self.angular_speed  # Ry-
        if 'l' in keys:
            velocity[4] += self.angular_speed  # Ry+
        if 'u' in keys:
            velocity[5] += self.angular_speed  # Rz+
        if 'o' in keys:
            velocity[5] -= self.angular_speed  # Rz-

        return velocity

    def control_loop(self):
        """控制循环：持续发送 speedL 指令"""
        control_rate = 1.0 / (self.speed_timeout * 5)  # 5倍于超时时间的频率
        period = 1.0 / control_rate

        print(f"\n控制线程启动 (更新频率: {control_rate:.1f}Hz)")

        while self.control_running:
            try:
                velocity = self.compute_velocity()

                # 如果有速度指令，发送 speedL
                if np.linalg.norm(velocity) > 0.001:
                    # speedL: [vx, vy, vz, wx, wy, wz], acceleration, time
                    self.rtde_c.speedL(
                        velocity.tolist(),
                        self.acceleration,
                        self.speed_timeout
                    )
                else:
                    # 没有按键，发送停止
                    self.rtde_c.speedStop(self.acceleration)

                time.sleep(period)

            except Exception as e:
                print(f"\n× 控制循环错误: {e}")
                break

        # 退出时确保停止
        try:
            self.rtde_c.speedStop(self.acceleration)
            print("\n机器人已停止")
        except Exception as e:
            print(f"\n× 停止失败: {e}")

    def start(self):
        """启动键盘控制"""
        self.running = True
        self.control_running = True
        self.print_controls()

        # 显示当前TCP位姿
        print("\n当前TCP位姿:")
        current_pose = self.rtde_r.getActualTCPPose()
        print(f"  位置 X: {current_pose[0]*1000:.2f}mm, Y: {current_pose[1]*1000:.2f}mm, Z: {current_pose[2]*1000:.2f}mm")
        print(f"  姿态 Rx: {np.degrees(current_pose[3]):.2f}°, Ry: {np.degrees(current_pose[4]):.2f}°, Rz: {np.degrees(current_pose[5]):.2f}°")

        # 显示当前夹爪状态（假定进入时为打开，与 gripper_closed 初始值一致）
        if self.gripper is not None:
            try:
                pos = self.gripper.get_current_position()
                print(f"\n当前夹爪位置: POS={pos}")
            except Exception as e:
                print(f"\n× 读取夹爪状态失败: {e}")

        # 启动控制线程
        self.control_thread = threading.Thread(target=self.control_loop, daemon=True)
        self.control_thread.start()

        # 启动键盘监听
        with keyboard.Listener(on_press=self.on_press, on_release=self.on_release) as listener:
            self.listener = listener
            listener.join()

        # 停止控制线程
        self.control_running = False
        if self.control_thread:
            self.control_thread.join(timeout=2.0)

        print("\n键盘控制已停止 / Keyboard control stopped")


def get_home_position():
    """
    获取 HOME 姿态的关节角度（各关节 link 相互垂直）
    Returns home position joint angles (links perpendicular to each other)

    返回值：关节角度列表（弧度）
    Returns: list of joint angles (radians)
    """
    # Home 姿态：各关节相互垂直
    # Joint 1 (Base):     0°
    # Joint 2 (Shoulder): -90°
    # Joint 3 (Elbow):    -90°
    # Joint 4 (Wrist1):   -90°
    # Joint 5 (Wrist2):   90°
    # Joint 6 (Wrist3):   0°

    home_joints = [
        0.0,                    # Joint 1 (Base): 0°
        -np.pi/2,              # Joint 2 (Shoulder): -90°
        -np.pi/2,              # Joint 3 (Elbow): -90°
        -np.pi/2,              # Joint 4 (Wrist1): -90°
        np.pi/2,               # Joint 5 (Wrist2): 90°
        0.0                     # Joint 6 (Wrist3): 0°
    ]

    return home_joints


def move_to_home(rtde_c, rtde_r, speed=0.5, acceleration=0.3):
    """
    移动到 HOME 姿态
    Move to HOME position

    参数:
        rtde_c: RTDE 控制接口
        rtde_r: RTDE 接收接口
        speed: 移动速度 (rad/s)
        acceleration: 加速度 (rad/s^2)

    返回: True if successful, False otherwise
    """
    try:
        print("\n" + "=" * 60)
        print("移动到 HOME 姿态（各关节 link 相互垂直）")
        print("Moving to HOME position (links perpendicular)")
        print("=" * 60)

        # 获取当前位置
        current_pos = rtde_r.getActualQ()
        print("\n当前关节位置:")
        print("Current joint positions:")
        for i, pos in enumerate(current_pos):
            print(f"  Joint {i+1}: {pos:.4f} rad ({np.degrees(pos):.2f}°)")

        # 获取目标 HOME 位置
        home_pos = get_home_position()
        print("\n目标 HOME 位置:")
        print("Target HOME position:")
        for i, pos in enumerate(home_pos):
            print(f"  Joint {i+1}: {pos:.4f} rad ({np.degrees(pos):.2f}°)")

        # 计算移动距离
        print("\n移动距离:")
        print("Movement distance:")
        max_delta = 0
        for i, (current, target) in enumerate(zip(current_pos, home_pos)):
            delta = abs(target - current)
            max_delta = max(max_delta, delta)
            print(f"  Joint {i+1}: {np.degrees(delta):.2f}°")

        print(f"\n最大移动角度: {np.degrees(max_delta):.2f}°")
        print(f"Maximum movement: {np.degrees(max_delta):.2f}°")

        # 请求确认
        print("\n警告: 请确保机械臂周围没有障碍物！")
        print("WARNING: Ensure the robot workspace is clear!")
        print("\n是否执行移动到 HOME 位置? (y/n): ", end="")
        response = input().strip().lower()

        if response != 'y':
            print("取消移动")
            print("Movement cancelled")
            return False

        # 执行移动
        print("\n开始移动到 HOME 位置...")
        print("Moving to HOME position...")
        rtde_c.moveJ(home_pos, speed=speed, acceleration=acceleration)

        print("✓ 移动完成！")
        print("✓ Movement completed!")

        # 验证位置
        time.sleep(0.5)
        actual_pos = rtde_r.getActualQ()
        print("\n实际到达位置:")
        print("Actual position reached:")
        for i, pos in enumerate(actual_pos):
            print(f"  Joint {i+1}: {pos:.4f} rad ({np.degrees(pos):.2f}°)")

        # 检查误差
        print("\n位置误差:")
        print("Position error:")
        for i, (actual, target) in enumerate(zip(actual_pos, home_pos)):
            error = abs(target - actual)
            print(f"  Joint {i+1}: {np.degrees(error):.4f}°")

        return True

    except Exception as e:
        print(f"\n× 移动失败: {e}")
        print(f"× Movement failed: {e}")
        return False


def test_with_rtde():
    """使用 ur_rtde 库测试 UR5E 连接和控制"""
    # 在 try 之前声明，保证 finally 里一定能引用到
    # Declared before the try so finally can always reference them.
    rtde_c = None
    rtde_r = None
    gripper = None

    try:
        import rtde_control
        import rtde_receive

        print("=" * 60)
        print("使用 ur_rtde 库测试 UR5E 机械臂")
        print("Testing UR5E with ur_rtde library")
        print("=" * 60)

        # UR5E 机械臂的 IP 地址（请根据实际情况修改）
        ROBOT_IP = "192.168.15.1"  # 修改为你的机械臂 IP

        print(f"\n正在连接到 UR5E @ {ROBOT_IP}...")
        print(f"Connecting to UR5E @ {ROBOT_IP}...")

        # 创建控制和接收接口
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

        print("✓ 连接成功！")
        print("✓ Connection successful!")

        # 连接夹爪（可选，通过 UR URCap socket，端口 63352）
        # Connect gripper (optional, via UR URCap socket, port 63352).
        if RobotiqGripper is None:
            print("\n(未安装 pynput 之外的夹爪依赖已跳过 / robotiq_gripper module not found, skipping)")
        else:
            try:
                print(f"\n正在连接夹爪 @ {ROBOT_IP}:{GRIPPER_PORT}...")
                gripper = RobotiqGripper()
                gripper.connect(ROBOT_IP, GRIPPER_PORT)
                if gripper.is_active():
                    print("✓ 夹爪已连接且已激活 / Gripper connected and already active")
                else:
                    print("✓ 夹爪已连接，但尚未激活 / Gripper connected but not yet activated")
                    print("警告: 激活将执行自动标定，夹爪会实际全开、全闭各一次！")
                    print("WARNING: Activation runs auto-calibration - the gripper will")
                    print("fully open and close for real. Make sure nothing is inside it.")
                    if input("是否激活夹爪? / Activate gripper? (y/n): ").strip().lower() == 'y':
                        gripper.activate(auto_calibrate=True)
                        print("✓ 夹爪激活完成 / Gripper activated")
                    else:
                        print("跳过夹爪激活，键盘 G 键将无效 / Skipped, G key will be a no-op")
                        gripper = None
            except Exception as e:
                print(f"× 夹爪连接失败，键盘控制仍可用（无夹爪）: {e}")
                print(f"× Gripper connection failed, keyboard control still works without it: {e}")
                gripper = None

        # 获取当前关节位置
        print("\n当前关节位置 (弧度):")
        print("Current joint positions (radians):")
        joint_pos = rtde_r.getActualQ()
        for i, pos in enumerate(joint_pos):
            print(f"  Joint {i+1}: {pos:.4f} rad ({np.degrees(pos):.2f}°)")

        # 获取当前工具位置 (TCP)
        print("\n当前工具位置 (笛卡尔坐标):")
        print("Current tool position (Cartesian):")
        tcp_pos = rtde_r.getActualTCPPose()
        print(f"  X: {tcp_pos[0]:.4f} m")
        print(f"  Y: {tcp_pos[1]:.4f} m")
        print(f"  Z: {tcp_pos[2]:.4f} m")
        print(f"  Rx: {tcp_pos[3]:.4f} rad")
        print(f"  Ry: {tcp_pos[4]:.4f} rad")
        print(f"  Rz: {tcp_pos[5]:.4f} rad")

        # 获取机器人状态
        print("\n机器人状态:")
        print("Robot status:")
        print(f"  运行模式: {rtde_r.getRobotMode()}")
        print(f"  安全状态: {rtde_r.getSafetyMode()}")

        # 测试选项菜单
        while True:
            print("\n" + "=" * 60)
            print("测试选项 / Test Options:")
            print("=" * 60)
            print("1. 移动到 HOME 姿态（各关节垂直）")
            print("   Move to HOME position (links perpendicular)")
            print("2. 显示当前 HOME 位置定义")
            print("   Show HOME position definition")
            print("3. 执行小幅移动测试")
            print("   Perform small movement test")
            print("4. 键盘控制TCP位姿")
            print("   Keyboard control TCP pose")
            print("q. 退出")
            print("   Quit")
            print("=" * 60)

            choice = input("\n请选择 / Choose (1/2/3/4/q): ").strip().lower()

            if choice == '1':
                # 移动到 HOME 姿态
                move_to_home(rtde_c, rtde_r)

            elif choice == '2':
                # 显示 HOME 位置定义
                print("\n" + "=" * 60)
                print("HOME 姿态定义（各关节 link 相互垂直）")
                print("HOME Position Definition (links perpendicular)")
                print("=" * 60)
                home_pos = get_home_position()
                print("\n关节角度:")
                print("Joint angles:")
                for i, pos in enumerate(home_pos):
                    print(f"  Joint {i+1}: {pos:.4f} rad ({np.degrees(pos):.2f}°)")
                print("\n说明:")
                print("Description:")
                print("  Joint 1 (Base):     0° - 正前方 / Front")
                print("  Joint 2 (Shoulder): -90° - 大臂垂直向上 / Upper arm vertical up")
                print("  Joint 3 (Elbow):    -90° - 小臂垂直向下 / Forearm vertical down")
                print("  Joint 4 (Wrist1):   -90° - 腕关节1 / Wrist1")
                print("  Joint 5 (Wrist2):   90° - 腕关节2 / Wrist2")
                print("  Joint 6 (Wrist3):   0° - 零位 / Zero position")

            elif choice == '3':
                # 小幅移动测试
                print("\n执行小幅移动测试...")
                print("Performing small movement test...")

                # 保存当前位置
                initial_pos = rtde_r.getActualQ()

                # 移动第 6 轴 5 度
                target_pos = list(initial_pos)
                target_pos[5] += np.radians(5)  # 移动 5 度

                print(f"移动关节 6: {np.degrees(initial_pos[5]):.2f}° -> {np.degrees(target_pos[5]):.2f}°")
                rtde_c.moveJ(target_pos, speed=0.5, acceleration=0.5)
                print("✓ 移动完成")

                time.sleep(0.5)

                # 返回初始位置
                print("返回初始位置...")
                rtde_c.moveJ(initial_pos, speed=0.5, acceleration=0.5)
                print("✓ 返回完成")

            elif choice == '4':
                # 键盘控制TCP位姿
                print("\n警告: 请确保机械臂周围没有障碍物！")
                print("WARNING: Ensure the robot workspace is clear!")
                print("\n是否启动键盘控制? (y/n): ", end="")
                response = input().strip().lower()

                if response == 'y':
                    try:
                        controller = KeyboardTCPController(rtde_c, rtde_r, gripper=gripper)
                        controller.start()
                    except KeyboardInterrupt:
                        print("\n用户中断控制 / Control interrupted by user")
                    except Exception as e:
                        print(f"\n× 键盘控制错误: {e}")
                else:
                    print("取消键盘控制 / Keyboard control cancelled")

            elif choice == 'q':
                break
            else:
                print("无效选择 / Invalid choice")

        print("\n✓ 测试完成")
        print("✓ Test completed")
        return True

    except ImportError as ie:
        print("× 缺少必要的库")
        print("× Missing required library")
        print("\n缺少的库:")
        print("Missing library:")
        if "rtde" in str(ie):
            print("  - ur_rtde")
            print("\n安装方法:")
            print("Installation:")
            print("  pip install ur-rtde")
        elif "pynput" in str(ie):
            print("  - pynput")
            print("\n安装方法:")
            print("Installation:")
            print("  pip install pynput")
        else:
            print(f"  {ie}")
        return False
    except Exception as e:
        print(f"\n× 错误: {e}")
        print(f"× Error: {e}")
        return False
    finally:
        # 必须无条件释放 RTDE 输入寄存器，否则机器人端会残留控制脚本，
        # 下次连接会报 "One of the RTDE input registers are already in use"。
        # Always release the RTDE input registers: a leftover control script on
        # the robot makes the next connect fail with "RTDE input registers are
        # already in use".
        if rtde_c is not None:
            try:
                rtde_c.speedStop(0.5)  # 先停运动，再撤脚本
            except Exception:
                pass
            try:
                rtde_c.stopScript()
            except Exception as e:
                print(f"× stopScript 失败: {e}")
            try:
                rtde_c.disconnect()
            except Exception:
                pass
        if rtde_r is not None:
            try:
                rtde_r.disconnect()
            except Exception:
                pass
        if gripper is not None and getattr(gripper, "socket", None) is not None:
            try:
                gripper.disconnect()
            except Exception:
                pass
        print("连接已关闭 / Connections closed")


def main():
    print("\n" + "=" * 60)
    print("UR5E 机械臂连接测试脚本")
    print("UR5E Robot Arm Connection Test Script")
    print("=" * 60)

    print("\n注意事项 / Important Notes:")
    print("1. 请确保机械臂已上电并处于远程控制模式")
    print("   Make sure the robot is powered on and in remote control mode")
    print("2. 请修改脚本中的 ROBOT_IP 为实际 IP 地址")
    print("   Modify ROBOT_IP in the script to match your robot's IP")
    print("3. 确保网络连接正常")
    print("   Ensure network connection is stable")

    print("\n选择测试库 / Choose test library:")
    print("1. ur_rtde ")
    print("q. 退出 / Quit")

    choice = input("\n请选择 / Please choose (1/q): ").strip()

    if choice == '1':
        success = test_with_rtde()
    elif choice.lower() == 'q':
        print("退出 / Exiting...")
        return
    else:
        print("无效选择 / Invalid choice")
        return

    if success:
        print("\n" + "=" * 60)
        print("测试成功！机械臂连接正常")
        print("Test successful! Robot connection is working")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("测试失败，请检查:")
        print("Test failed, please check:")
        print("1. 机械臂 IP 地址是否正确")
        print("   Robot IP address is correct")
        print("2. 网络连接是否正常")
        print("   Network connection is stable")
        print("3. 机械臂是否处于远程控制模式")
        print("   Robot is in remote control mode")
        print("4. 所需的 Python 库是否已安装")
        print("   Required Python libraries are installed")
        print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断 / User interrupted")
        sys.exit(0)
