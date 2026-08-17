# UR5E 机械臂测试指南 / UR5E Robot Arm Test Guide

## 环境配置 / Environment Setup

### 1. 激活 conda 环境
```bash
conda activate RLinf
```

### 2. 安装 UR 机械臂控制库 / Install UR Robot Control Libraries

#### 方案 A: ur_rtde (推荐 / Recommended)
```bash
pip install ur-rtde
```

**优点 / Advantages:**
- 官方推荐的实时数据交换接口
- 性能好，延迟低
- 支持所有 UR 机器人（CB3 和 e-Series）

#### 方案 B: python-urx
```bash
pip install python-urx
```

**优点 / Advantages:**
- 简单易用的高级 API
- 适合快速原型开发

### 3. 网络配置 / Network Configuration

确保你的电脑与 UR5E 机械臂在同一网络，或者可以直接连接：

**示例网络配置:**
- 机械臂 IP: `192.168.1.100`
- 电脑 IP: `192.168.1.x` (同一网段)
- 子网掩码: `255.255.255.0`

**测试连接:**
```bash
ping 192.168.1.100
```

## 使用测试脚本 / Using the Test Script

### 1. 修改 IP 地址
打开 `test_ur5e_control.py`，修改 `ROBOT_IP` 为你的机械臂实际 IP：

```python
ROBOT_IP = "192.168.1.100"  # 修改为你的机械臂 IP
```

### 2. 运行测试脚本
```bash
cd /home/pksun/UR_programs/RLinf
python test_ur5e_control.py
```

### 3. 脚本功能说明

测试脚本会：
1. 连接到 UR5E 机械臂
2. 读取当前关节位置和工具位置
3. （可选）执行小幅移动测试
4. 安全关闭连接

## 安全注意事项 / Safety Precautions

⚠️ **重要提醒:**

1. **确保机械臂周围无障碍物和人员**
2. **首次测试时建议使用低速模式**
3. **随时准备按下急停按钮**
4. **在教示器上设置安全限制**
5. **测试前确认工作空间安全**

## 故障排查 / Troubleshooting

### 连接失败 / Connection Failed

**可能原因:**
1. IP 地址不正确
2. 网络不通（尝试 ping 机械臂 IP）
3. 机械臂未处于远程控制模式
4. 防火墙阻止连接

**解决方法:**
```bash
# 检查网络连接
ping 192.168.1.100

# 检查端口是否开放
nc -zv 192.168.1.100 30003  # ur_rtde 使用的端口
nc -zv 192.168.1.100 30002  # python-urx 使用的端口
```

### 库导入错误 / Import Error

```bash
# 确认已激活正确的 conda 环境
conda activate RLinf

# 重新安装库
pip install --upgrade ur-rtde
# 或
pip install --upgrade python-urx
```

### 权限错误 / Permission Error

确保教示器上已启用远程控制：
1. 打开教示器
2. 进入 `Program` -> `URCaps` -> `Remote Control`
3. 启用远程控制功能

## 高级用法示例 / Advanced Usage Examples

### 示例 1: 读取关节位置
```python
import rtde_receive

rtde_r = rtde_receive.RTDEReceiveInterface("192.168.1.100")
joint_positions = rtde_r.getActualQ()
print(f"Joint positions: {joint_positions}")
rtde_r.disconnect()
```

### 示例 2: 移动到指定关节位置
```python
import rtde_control
import math

rtde_c = rtde_control.RTDEControlInterface("192.168.1.100")

# 目标关节位置（弧度）
target_joints = [0, -math.pi/2, math.pi/2, -math.pi/2, -math.pi/2, 0]

# 执行移动
rtde_c.moveJ(target_joints, speed=0.5, acceleration=0.3)

rtde_c.stopScript()
rtde_c.disconnect()
```

### 示例 3: 笛卡尔空间移动
```python
import rtde_control

rtde_c = rtde_control.RTDEControlInterface("192.168.1.100")

# 目标位置 [x, y, z, rx, ry, rz]（米和弧度）
target_pose = [0.3, -0.2, 0.5, 0, 3.14, 0]

# 执行线性移动
rtde_c.moveL(target_pose, speed=0.1, acceleration=0.1)

rtde_c.stopScript()
rtde_c.disconnect()
```

## 下一步 / Next Steps

1. **熟悉基本操作**: 使用测试脚本熟悉机械臂控制
2. **学习 UR API**: 阅读 [ur_rtde 文档](https://sdurobotics.gitlab.io/ur_rtde/)
3. **集成到项目**: 将控制代码集成到你的应用中
4. **视觉集成**: 如需视觉功能，可配合 OpenCV 或 ROS

## 参考资源 / References

- [UR Robot 官方文档](https://www.universal-robots.com/download/)
- [ur_rtde GitHub](https://gitlab.com/sdurobotics/ur_rtde)
- [python-urx GitHub](https://github.com/SintefManufacturing/python-urx)
- [UR RTDE Guide](https://www.universal-robots.com/articles/ur/interface-communication/real-time-data-exchange-rtde-guide/)

## 技术支持 / Technical Support

如有问题，可以：
1. 查看 UR 官方文档
2. 检查 ur_rtde 的 GitLab Issues
3. 参考 ROS-Industrial UR 驱动包

---

**创建时间**: 2026-08-13  
**适用于**: UR5E 机械臂  
**测试环境**: Python 3.12, conda 环境
