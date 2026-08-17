# Basler 相机测试指南 / Basler Camera Test Guide

## 系统配置 / System Configuration

### 相机配置信息
- **相机 1**: 192.168.20.10
- **相机 2**: 192.168.50.10
- **相机 3**: 192.168.40.10

## 环境准备 / Environment Setup

### 1. 激活 conda 环境
```bash
conda activate RLinf
```

### 2. 已安装的库
✓ `pypylon` - Basler 相机 Python SDK (已安装)

## 网络配置 / Network Configuration

由于三个相机在不同的网段，需要配置多个网络接口或使用网络交换机。

### 方案 A: 多网口配置
如果有多个网口，分别配置：
- 网口 1: `192.168.20.x` (连接相机1)
- 网口 2: `192.168.50.x` (连接相机2)
- 网口 3: `192.168.40.x` (连接相机3)

### 方案 B: 使用交换机
使用支持 VLAN 或路由功能的交换机，将所有相机连接到同一交换机。

### 检查网络连接
```bash
# 测试每个相机的连接
ping 192.168.20.10
ping 192.168.50.10
ping 192.168.40.10
```

## 使用测试脚本 / Using the Test Script

### 运行测试
```bash
cd /home/pksun/UR_programs/RLinf
python test_basler_cameras.py
```

### 测试选项

**选项 1: 网络连接测试**
- 快速检查与每个相机的网络连通性
- 使用 ping 测试

**选项 2: 相机连接和图像抓取测试**
- 搜索并连接所有 Basler 相机
- 抓取测试图像
- 显示图像分辨率和数据类型

**选项 3: 完整测试**
- 先进行网络测试
- 再进行相机测试
- 提供完整的测试报告

## 测试脚本功能 / Test Script Features

### 自动功能
1. **设备发现**: 自动搜索所有连接的 Basler 相机
2. **信息显示**: 显示相机型号、序列号、IP 地址
3. **图像抓取**: 从每个相机抓取测试图像
4. **状态报告**: 详细的成功/失败报告

### 输出信息
- 相机数量
- 每个相机的详细信息（型号、序列号、IP）
- 图像分辨率
- 测试结果汇总

## 故障排查 / Troubleshooting

### 问题 1: 找不到相机
**可能原因:**
- 相机未上电
- 网络连接问题
- IP 地址配置错误
- 防火墙阻止连接

**解决方法:**
```bash
# 1. 检查网络连接
ping 192.168.20.10

# 2. 检查网络接口配置
ip addr show

# 3. 检查防火墙规则
sudo iptables -L

# 4. 使用 Basler Pylon Viewer 工具确认相机可见
```

### 问题 2: 相机连接后无法抓取图像
**可能原因:**
- 相机正在被其他程序使用
- 相机设置错误
- 带宽不足

**解决方法:**
1. 关闭其他使用相机的程序
2. 重启相机电源
3. 检查网络带宽配置

### 问题 3: 只能找到部分相机
**可能原因:**
- 某些相机的网络未正确配置
- 网络路由问题

**解决方法:**
```bash
# 检查路由表
route -n

# 添加路由（如需要）
sudo ip route add 192.168.20.0/24 dev eth0
sudo ip route add 192.168.50.0/24 dev eth1
sudo ip route add 192.168.40.0/24 dev eth2
```

## 高级用法示例 / Advanced Usage Examples

### 示例 1: 连接指定 IP 的相机
```python
from pypylon import pylon

# 创建传输层工厂
tlFactory = pylon.TlFactory.GetInstance()

# 搜索特定 IP 的相机
devices = tlFactory.EnumerateDevices()
for device in devices:
    if device.GetIpAddress() == "192.168.20.10":
        camera = pylon.InstantCamera(tlFactory.CreateDevice(device))
        camera.Open()
        print(f"已连接相机: {camera.GetDeviceInfo().GetModelName()}")
        camera.Close()
        break
```

### 示例 2: 持续抓取图像
```python
from pypylon import pylon
import cv2

tlFactory = pylon.TlFactory.GetInstance()
camera = pylon.InstantCamera(tlFactory.CreateFirstDevice())

camera.Open()
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

try:
    while camera.IsGrabbing():
        grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
        
        if grabResult.GrabSucceeded():
            image = grabResult.Array
            # 处理图像...
            print(f"捕获图像: {image.shape}")
            
        grabResult.Release()
        
except KeyboardInterrupt:
    print("停止抓取")

camera.StopGrabbing()
camera.Close()
```

### 示例 3: 同时从多个相机抓取
```python
from pypylon import pylon

# 创建相机阵列
cameras = pylon.InstantCameraArray(3)

tlFactory = pylon.TlFactory.GetInstance()
devices = tlFactory.EnumerateDevices()

for i, device in enumerate(devices[:3]):
    cameras[i].Attach(tlFactory.CreateDevice(device))
    cameras[i].Open()

# 开始抓取
cameras.StartGrabbing()

# 从所有相机抓取一帧
for i in range(len(cameras)):
    grabResult = cameras[i].RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
    if grabResult.GrabSucceeded():
        image = grabResult.Array
        print(f"相机 {i+1} 图像尺寸: {image.shape}")
    grabResult.Release()

# 停止并关闭
cameras.StopGrabbing()
for camera in cameras:
    camera.Close()
```

### 示例 4: 保存图像
```python
from pypylon import pylon
import numpy as np
from PIL import Image

tlFactory = pylon.TlFactory.GetInstance()
camera = pylon.InstantCamera(tlFactory.CreateFirstDevice())

camera.Open()
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)

if grabResult.GrabSucceeded():
    image = grabResult.Array
    
    # 保存为 PNG
    img = Image.fromarray(image)
    img.save("captured_image.png")
    print("图像已保存")

grabResult.Release()
camera.StopGrabbing()
camera.Close()
```

## 相机参数配置 / Camera Parameter Configuration

### 常用参数设置
```python
from pypylon import pylon

camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
camera.Open()

# 设置曝光时间（微秒）
camera.ExposureTime.SetValue(10000)  # 10ms

# 设置增益
camera.Gain.SetValue(0)  # dB

# 设置像素格式
camera.PixelFormat.SetValue("Mono8")  # 或 "RGB8", "BayerRG8" 等

# 设置帧率
camera.AcquisitionFrameRateEnable.SetValue(True)
camera.AcquisitionFrameRate.SetValue(30)  # 30 fps

# 设置 ROI（感兴趣区域）
camera.Width.SetValue(1920)
camera.Height.SetValue(1080)
camera.OffsetX.SetValue(0)
camera.OffsetY.SetValue(0)

camera.Close()
```

## 性能优化建议 / Performance Optimization

1. **使用千兆网口**: 确保使用千兆以太网接口
2. **调整网络缓冲区**: 增加接收缓冲区大小
3. **使用最新驱动**: 保持 Pylon SDK 更新
4. **减少图像大小**: 使用 ROI 或降低分辨率
5. **优化触发模式**: 使用硬件触发而非软件触发

## 推荐工具 / Recommended Tools

- **Pylon Viewer**: Basler 官方的图形化相机配置工具
- **Wireshark**: 网络流量分析，排查网络问题
- **iperf3**: 测试网络带宽

## 参考资源 / References

- [Basler 官方文档](https://docs.baslerweb.com/)
- [pypylon GitHub](https://github.com/basler/pypylon)
- [Pylon SDK 下载](https://www.baslerweb.com/en/downloads/software-downloads/)

## 技术支持 / Technical Support

如遇到问题：
1. 查看 Basler 官方文档
2. 使用 Pylon Viewer 确认相机状态
3. 检查 pypylon GitHub Issues
4. 联系 Basler 技术支持

---

**创建时间**: 2026-08-13  
**适用于**: Basler 工业相机  
**测试环境**: Python 3.12, pypylon 26.7
