#!/usr/bin/env python3
"""
Basler相机连接测试脚本
Test script for Basler cameras connection

依赖: pypylon, opencv-python
Dependencies: pypylon, opencv-python
"""

import sys
import time
import numpy as np
import os
import warnings

# 过滤pypylon的弃用警告
warnings.filterwarnings('ignore', category=DeprecationWarning)

# 尝试导入pypylon
try:
    from pypylon import pylon
    PYPYLON_AVAILABLE = True
except ImportError:
    PYPYLON_AVAILABLE = False
    print("警告: pypylon未安装，相机功能将不可用")
    print("Warning: pypylon not installed, camera features unavailable")

# 尝试导入OpenCV
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    print("警告: OpenCV未安装，预览功能将不可用")
    print("Warning: OpenCV not installed, preview features unavailable")


def test_basler_cameras():
    """测试 Basler 相机连接"""
    if not PYPYLON_AVAILABLE:
        print("错误: pypylon未安装，无法继续")
        print("Error: pypylon not installed, cannot continue")
        return False

    try:
        print("=" * 60)
        print("Basler 相机连接测试")
        print("Basler Cameras Connection Test")
        print("=" * 60)

        # 相机 IP 地址列表
        CAMERA_IPS = [
            "192.168.20.10",
            "192.168.50.10",
            "192.168.40.10"
        ]

        print(f"\n目标相机数量: {len(CAMERA_IPS)}")
        print(f"Target camera count: {len(CAMERA_IPS)}")
        print(f"IP 地址: {', '.join(CAMERA_IPS)}\n")

        # 创建设备工厂
        tlFactory = pylon.TlFactory.GetInstance()
        devices = tlFactory.EnumerateDevices()

        if len(devices) == 0:
            print("❌ 未检测到任何相机设备")
            print("❌ No camera devices detected")
            return False

        print(f"✓ 检测到 {len(devices)} 个相机设备")
        print(f"✓ Detected {len(devices)} camera device(s)\n")

        # 显示每个设备的信息
        for i, device in enumerate(devices):
            print(f"设备 {i + 1} / Device {i + 1}:")
            print(f"  型号 / Model: {device.GetModelName()}")
            print(f"  序列号 / Serial: {device.GetSerialNumber()}")
            print(f"  IP地址 / IP: {device.GetIpAddress()}")
            print()

        # 测试连接每个相机
        success_count = 0
        for ip in CAMERA_IPS:
            print(f"正在测试相机 {ip} / Testing camera {ip}...")

            # 查找对应IP的设备
            device_found = None
            for device in devices:
                if device.GetIpAddress() == ip:
                    device_found = device
                    break

            if device_found is None:
                print(f"  ❌ 未找到IP为 {ip} 的相机")
                print(f"  ❌ Camera with IP {ip} not found")
                continue

            try:
                # 创建相机实例
                camera = pylon.InstantCamera(tlFactory.CreateDevice(device_found))
                camera.Open()

                print(f"  ✓ 成功连接到相机")
                print(f"  ✓ Successfully connected to camera")

                # 获取一帧图像
                camera.StartGrabbing(1)
                grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)

                if grabResult.GrabSucceeded():
                    image = grabResult.Array
                    print(f"  ✓ 成功获取图像: {image.shape}")
                    print(f"  ✓ Successfully captured image: {image.shape}")
                    success_count += 1
                else:
                    print(f"  ❌ 获取图像失败")
                    print(f"  ❌ Failed to capture image")

                grabResult.Release()
                camera.Close()

            except Exception as e:
                print(f"  ❌ 相机连接或图像获取失败: {e}")
                print(f"  ❌ Camera connection or capture failed: {e}")

            print()

        # 总结
        print("=" * 60)
        print(f"测试完成 / Test completed")
        print(f"成功连接: {success_count}/{len(CAMERA_IPS)} 相机")
        print(f"Successfully connected: {success_count}/{len(CAMERA_IPS)} cameras")
        print("=" * 60)

        return success_count > 0

    except Exception as e:
        print(f"❌ 测试过程中发生错误: {e}")
        print(f"❌ Error during testing: {e}")
        return False


def preview_cameras():
    """实时预览相机画面"""
    if not PYPYLON_AVAILABLE:
        print("错误: pypylon未安装，无法继续")
        print("Error: pypylon not installed, cannot continue")
        return False

    if not OPENCV_AVAILABLE:
        print("错误: OpenCV未安装，无法使用预览功能")
        print("Error: OpenCV not installed, preview feature unavailable")
        return False

    try:
        print("=" * 60)
        print("Basler 相机实时预览")
        print("Basler Camera Live Preview")
        print("=" * 60)

        # 相机 IP 地址列表
        CAMERA_IPS = [
            "192.168.20.10",
            "192.168.50.10",
            "192.168.40.10"
        ]

        print(f"\n目标相机数量: {len(CAMERA_IPS)}")
        print(f"Target camera count: {len(CAMERA_IPS)}")
        print(f"IP 地址: {', '.join(CAMERA_IPS)}\n")

        # 创建设备工厂并枚举设备
        tlFactory = pylon.TlFactory.GetInstance()
        devices = tlFactory.EnumerateDevices()

        if len(devices) == 0:
            print("❌ 未检测到任何相机设备")
            print("❌ No camera devices detected")
            return False

        print(f"✓ 检测到 {len(devices)} 个相机设备")
        print(f"✓ Detected {len(devices)} camera device(s)\n")

        # 创建相机实例列表
        cameras = []
        camera_info = []

        for ip in CAMERA_IPS:
            device_found = None
            for device in devices:
                if device.GetIpAddress() == ip:
                    device_found = device
                    break

            if device_found is None:
                print(f"⚠ 未找到IP为 {ip} 的相机，跳过")
                print(f"⚠ Camera with IP {ip} not found, skipping")
                continue

            try:
                camera = pylon.InstantCamera(tlFactory.CreateDevice(device_found))
                camera.Open()

                # 检查像素格式（仅显示信息，不修改）
                try:
                    current_format = camera.PixelFormat.GetValue()
                    print(f"  像素格式 / Pixel format: {current_format}")
                except Exception as e:
                    print(f"  无法读取像素格式 / Cannot read pixel format: {e}")

                # 配置相机为连续采集模式
                camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

                cameras.append(camera)
                camera_info.append({
                    'ip': ip,
                    'model': device_found.GetModelName(),
                    'serial': device_found.GetSerialNumber()
                })

                print(f"✓ 相机 {ip} 已连接并开始采集")
                print(f"✓ Camera {ip} connected and grabbing started")

            except Exception as e:
                print(f"❌ 无法连接相机 {ip}: {e}")
                print(f"❌ Failed to connect camera {ip}: {e}")

        if len(cameras) == 0:
            print("\n❌ 没有可用的相机")
            print("❌ No cameras available")
            return False

        print(f"\n成功连接 {len(cameras)} 个相机")
        print(f"Successfully connected {len(cameras)} camera(s)")
        print("\n操作说明 / Instructions:")
        print("  - 按 'q' 或 ESC 退出预览 / Press 'q' or ESC to quit")
        print("  - 按 's' 保存当前画面 / Press 's' to save current frames")
        print("  - 按 '1', '2', '3' 切换单相机显示 / Press '1', '2', '3' to view single camera")
        print("  - 按 'a' 显示所有相机 / Press 'a' to view all cameras")
        print()

        # 创建图像格式转换器
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

        current_view = 'all'  # 'all' or camera index
        frame_count = 0

        while True:
            frames = []

            # 从所有相机获取图像
            for idx, camera in enumerate(cameras):
                if camera.IsGrabbing():
                    grabResult = camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)

                    if grabResult.GrabSucceeded():
                        # 使用转换器将Bayer格式转换为BGR
                        image = converter.Convert(grabResult)
                        image = image.GetArray()

                        # 调试：打印图像信息（仅第一帧）
                        if frame_count == 0 and idx == 0:
                            print(f"\n调试信息 / Debug info:")
                            print(f"  图像形状 / Shape: {image.shape}")
                            print(f"  数据类型 / Dtype: {image.dtype}")
                            if len(image.shape) == 3:
                                print(f"  通道数 / Channels: {image.shape[2]}")

                        # 添加相机信息文本
                        info = camera_info[idx]
                        cv2.putText(image, f"Camera: {info['ip']}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(image, f"Model: {info['model']}", (10, 60),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                        cv2.putText(image, f"Frame: {frame_count}", (10, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

                        frames.append(image)

                    grabResult.Release()

            if len(frames) == 0:
                continue

            frame_count += 1

            # 显示图像
            if current_view == 'all':
                # 显示所有相机（拼接或多窗口）
                if len(frames) == 1:
                    cv2.imshow('Basler Camera Preview - All', frames[0])
                else:
                    # 拼接多个相机画面
                    # 调整所有图像到相同大小
                    target_height = 480
                    resized_frames = []
                    for frame in frames:
                        aspect_ratio = frame.shape[1] / frame.shape[0]
                        target_width = int(target_height * aspect_ratio)
                        resized = cv2.resize(frame, (target_width, target_height))
                        resized_frames.append(resized)

                    # 水平拼接
                    combined = np.hstack(resized_frames)
                    cv2.imshow('Basler Camera Preview - All', combined)
            else:
                # 显示单个相机
                idx = int(current_view)
                if idx < len(frames):
                    cv2.imshow(f'Basler Camera Preview - Camera {idx + 1}', frames[idx])

            # 处理键盘输入
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # q 或 ESC
                print("\n退出预览 / Exiting preview...")
                break
            elif key == ord('s'):
                # 保存当前画面
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                for idx, frame in enumerate(frames):
                    filename = f"camera_{camera_info[idx]['ip'].replace('.', '_')}_{timestamp}.png"
                    cv2.imwrite(filename, frame)
                    print(f"已保存 / Saved: {filename}")
            elif key == ord('a'):
                current_view = 'all'
                cv2.destroyAllWindows()
            elif key in [ord('1'), ord('2'), ord('3')]:
                idx = int(chr(key)) - 1
                if idx < len(cameras):
                    current_view = str(idx)
                    cv2.destroyAllWindows()

        # 清理资源
        cv2.destroyAllWindows()
        for camera in cameras:
            camera.StopGrabbing()
            camera.Close()

        print("✓ 预览结束，资源已释放")
        print("✓ Preview ended, resources released")
        return True

    except Exception as e:
        print(f"❌ 预览过程中发生错误: {e}")
        print(f"❌ Error during preview: {e}")
        import traceback
        traceback.print_exc()

        # 确保清理资源
        cv2.destroyAllWindows()
        try:
            for camera in cameras:
                if camera.IsGrabbing():
                    camera.StopGrabbing()
                if camera.IsOpen():
                    camera.Close()
        except:
            pass

        return False


if __name__ == "__main__":
    print("\nBasler相机测试工具 / Basler Camera Test Tool")
    print("=" * 60)

    if len(sys.argv) > 1:
        command = sys.argv[1]

        if command == "test":
            test_basler_cameras()
        elif command == "preview":
            preview_cameras()
        else:
            print(f"未知命令: {command}")
            print(f"Unknown command: {command}")
            print("\n可用命令 / Available commands:")
            print("  test    - 测试相机连接 / Test camera connection")
            print("  preview - 实时预览相机画面 / Live camera preview")
    else:
        # 交互式菜单
        while True:
            print("\n请选择操作 / Please select an option:")
            print("1. 测试相机连接 / Test camera connection")
            print("2. 实时预览相机画面 / Live camera preview")
            print("q. 退出 / Quit")

            choice = input("\n输入选项 / Enter choice: ").strip().lower()

            if choice == '1' or choice == 'test':
                test_basler_cameras()
            elif choice == '2' or choice == 'preview':
                preview_cameras()
            elif choice == 'q' or choice == 'quit':
                print("退出程序 / Exiting...")
                break
            else:
                print("无效选项 / Invalid option")
