from pypylon import pylon

# 获取所有相机
tlFactory = pylon.TlFactory.GetInstance()
devices = tlFactory.EnumerateDevices()

for i, device in enumerate(devices):
    print(f"Camera {i}:")
    print(f"  Serial Number: {device.GetSerialNumber()}")
    print(f"  Model Name: {device.GetModelName()}")
    print(f"  User ID: {device.GetUserDefinedName()}")
