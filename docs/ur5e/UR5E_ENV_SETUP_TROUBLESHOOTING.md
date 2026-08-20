# UR5e 数据采集环境配置问题修复指南

根据启动前检查脚本的结果，需要解决以下问题：

## 🔴 关键问题（必须解决）

### 1. Hydra 未安装

**错误：** `hydra 未安装`

**解决方法：**
```bash
# 安装 hydra-core
pip install hydra-core

# 或者如果项目有 requirements.txt
pip install -r requirements.txt
```

### 2. UR5e 机器人无法连接

**错误：** `无法连接到 UR5e (192.168.1.10)`

**可能原因和解决方法：**

#### 方案 1: 机器人未开机或不在同一网络
```bash
# 检查网络连接
ping 192.168.1.10

# 如果无法 ping 通，检查：
# - 机器人是否开机
# - 网络线缆是否连接
# - 是否在同一子网
```

#### 方案 2: IP 地址不正确
如果你的 UR5e 使用不同的 IP 地址，需要更新配置文件：

**位置 1:** `examples/embodiment/config/realworld_collect_data_ur5e.yaml` 第 24 行
```yaml
robot_ip: "192.168.1.10"  # 改为实际 IP
```

**位置 2:** `examples/embodiment/config/env/realworld_ur5e_peg_manipulation.yaml` 第 44 行
```yaml
robot_ip: "192.168.1.10"  # 改为实际 IP
```

#### 方案 3: 测试时可以先忽略（使用 dummy 模式）
如果暂时没有真实机器人，可以启用 dummy 模式进行软件测试：

在 `examples/embodiment/config/env/realworld_ur5e_peg_manipulation.yaml` 中：
```yaml
override_cfg:
  is_dummy: True  # 改为 True 启用仿真模式
```

⚠️ **注意：** dummy 模式只能测试软件流程，不能测试真实的机器人控制和相机录制。

## 🟡 警告问题（建议解决）

### 3. pypylon 未安装（Basler 相机驱动）

**警告：** `pypylon 未安装，无法检测相机`

**解决方法：**

#### 步骤 1: 安装 Basler Pylon SDK
```bash
# 下载 Basler Pylon SDK
# 访问: https://www.baslerweb.com/en/downloads/software-downloads/

# Ubuntu/Debian 安装示例
# 下载 .deb 包后：
sudo dpkg -i pylon_X.X.X_amd64.deb
sudo apt-get install -f
```

#### 步骤 2: 安装 pypylon
```bash
pip install pypylon
```

#### 步骤 3: 验证安装
```bash
# 列出所有相机
pypylon list-cameras

# 或使用 Python
python3 -c "from pypylon import pylon; devices = pylon.TlFactory.GetInstance().EnumerateDevices(); print(f'找到 {len(devices)} 个相机'); [print(f'  {i+1}. {d.GetSerialNumber()}') for i, d in enumerate(devices)]"
```

### 4. 配置文件中的相机序列号

**警告：** 配置文件使用占位符 `BASLER_SERIAL_X`

**修复步骤：**

1. **获取实际相机序列号：**
```bash
pypylon list-cameras
# 或
python3 -c "from pypylon import pylon; [print(d.GetSerialNumber()) for d in pylon.TlFactory.GetInstance().EnumerateDevices()]"
```

假设输出：
```
24012345
24012346
24012347
```

2. **更新配置文件：**

编辑 `examples/embodiment/config/realworld_collect_data_ur5e.yaml` 第 62-65 行：

**修改前：**
```yaml
camera_names:
  "BASLER_SERIAL_1": wrist_0
  "BASLER_SERIAL_2": wrist_1
  "BASLER_SERIAL_3": wrist_2
```

**修改后：**
```yaml
camera_names:
  "24012345": wrist_0  # 替换为实际序列号
  "24012346": wrist_1
  "24012347": wrist_2
```

3. **同时更新第 25 行的 camera_serials：**
```yaml
camera_serials: ["24012345", "24012346", "24012347"]  # 实际序列号
```

### 5. Robotiq 夹爪串口

**警告：** `未检测到串口设备`

这是可选的，只有在使用 Robotiq 夹爪时才需要。

**如果使用夹爪：**
```bash
# 连接夹爪后检查
ls -l /dev/ttyUSB*

# 添加用户到 dialout 组（避免权限问题）
sudo usermod -a -G dialout $USER
# 需要重新登录才能生效

# 在配置文件中设置串口
# realworld_collect_data_ur5e.yaml 第 60 行
gripper_port: "/dev/ttyUSB0"  # 使用实际串口路径
```

**如果不使用夹爪：**
```yaml
gripper_port: null  # 保持 null，忽略警告
```

## 📋 完整修复清单

### 必须完成：
- [ ] 安装 hydra-core: `pip install hydra-core`
- [ ] 确认 UR5e IP 地址或启用 dummy 模式进行测试
- [ ] 如果使用 Basler 相机，安装 pypylon 并更新配置文件中的序列号

### 可选完成：
- [ ] 如果使用夹爪，配置串口路径
- [ ] 创建日志目录（会自动创建，但可以预先创建）

## 🚀 修复后验证

### 1. 安装依赖
```bash
cd /home/pksun/UR_programs/RLinf/RLinf_UR5E

# 安装必要的 Python 包
pip install hydra-core pypylon

# 或者如果有 requirements.txt
pip install -r requirements.txt
```

### 2. 获取并更新相机序列号
```bash
# 获取相机序列号
pypylon list-cameras

# 手动编辑配置文件，替换序列号
nano examples/embodiment/config/realworld_collect_data_ur5e.yaml
# 或使用你喜欢的编辑器
```

### 3. 重新运行检查脚本
```bash
bash examples/embodiment/pre_test_check.sh
```

期望输出：
```
==========================================
检查结果汇总
==========================================
通过: X
警告: 0-2
失败: 0

✓ 所有关键检查通过！
```

### 4. 启动测试
```bash
bash examples/embodiment/collect_data.sh realworld_collect_data_ur5e
```

## 💡 测试建议

### 阶段 1: 软件流程测试（无真实硬件）
如果暂时没有硬件，可以先测试软件流程：

1. 启用 dummy 模式：
```yaml
# env/realworld_ur5e_peg_manipulation.yaml
override_cfg:
  is_dummy: True
```

2. 禁用相机：
```yaml
override_cfg:
  enable_camera_player: False
```

3. 运行检查配置加载是否正确

### 阶段 2: 硬件连接测试
硬件准备好后：

1. 恢复真实模式：`is_dummy: False`
2. 启用相机：`enable_camera_player: True`
3. 运行 pre_test_check.sh 确认硬件连接
4. 运行数据采集脚本，测试 2 个 episode

### 阶段 3: 完整任务测试
流程验证通过后：

1. 增加采集数量：`num_data_episodes: 50+`
2. 调整任务配置（四个端口拔棒子）
3. 启用任务描述记录：`record_task_description: True`
4. 正式采集数据

## 📞 常见问题

### Q: hydra 安装后仍然报错 "No module named 'hydra'"
A: 检查是否在正确的 Python 环境中安装：
```bash
which python3
python3 -m pip install hydra-core
```

### Q: pypylon 安装失败
A: 需要先安装 Pylon SDK，然后再安装 pypylon。参考上面的步骤 3。

### Q: 机器人连接超时
A: 检查：
- 机器人示教器上是否在远程控制模式
- 防火墙是否阻止连接
- 是否有其他程序占用机器人连接

### Q: 相机初始化失败 "Device not found"
A: 
- 检查 USB 连接（建议使用 USB 3.0）
- 检查相机供电
- 使用 `pypylon list-cameras` 确认相机可见
- 确认配置文件中的序列号正确

---

**下一步：** 修复上述问题后，运行 `bash examples/embodiment/pre_test_check.sh` 验证所有检查通过。
