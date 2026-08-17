import cv2
from pypylon import pylon
import numpy as np

# 1. 实例化相机并连接所有检测到的相机
tl_factory = pylon.TlFactory.GetInstance()
devices = tl_factory.EnumerateDevices()

if len(devices) < 3:
    raise RuntimeError(f"检测到 {len(devices)} 台相机，需要至少3台！请检查连接。")

# 创建并打开3台相机
cameras = []
for i in range(3):
    camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[i]))
    camera.Open()
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    cameras.append(camera)
    print(f"相机 {i+1} 已连接: {devices[i].GetModelName()}")

# 创建图像格式转换器
converter = pylon.ImageFormatConverter()
converter.OutputPixelFormat = pylon.PixelType_BGR8packed
converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

# 获取屏幕尺寸（假设最大窗口高度为屏幕的80%）
screen_height = 1080  # 可以根据实际屏幕调整
max_display_height = int(screen_height * 0.8)

print("开始读取3个相机画面，按 'q' 键退出...")

while all(cam.IsGrabbing() for cam in cameras):
    images = []

    # 从每台相机抓取图像
    for i, camera in enumerate(cameras):
        grabResult = camera.RetrieveResult(1000, pylon.TimeoutHandling_Return)

        if grabResult and grabResult.GrabSucceeded():
            image = converter.Convert(grabResult)
            img = image.GetArray()
            images.append(img)
            grabResult.Release()
        else:
            # 如果抓取失败，使用黑色占位图像
            if images:
                images.append(np.zeros_like(images[0]))
            else:
                images.append(np.zeros((480, 640, 3), dtype=np.uint8))

    # 如果成功获取所有图像，进行拼接显示
    if len(images) == 3:
        # 确保所有图像尺寸一致
        h, w = images[0].shape[:2]
        for i in range(1, 3):
            images[i] = cv2.resize(images[i], (w, h))

        # 水平拼接3个图像
        combined = np.hstack(images)

        # 计算缩放比例以适应屏幕
        combined_h, combined_w = combined.shape[:2]
        if combined_h > max_display_height:
            scale = max_display_height / combined_h
            new_w = int(combined_w * scale)
            new_h = int(combined_h * scale)
            combined = cv2.resize(combined, (new_w, new_h))

        # 添加相机标签
        cv2.putText(combined, "Camera 1", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        cv2.putText(combined, "Camera 2", (combined.shape[1]//3 + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(combined, "Camera 3", (combined.shape[1]*2//3 + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 显示拼接后的图像
        cv2.imshow("3 Basler Cameras", combined)

    # 按 'q' 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放所有资源
for camera in cameras:
    camera.StopGrabbing()
    camera.Close()

cv2.destroyAllWindows()
print("所有相机已关闭")