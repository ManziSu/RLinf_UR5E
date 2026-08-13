UR5e 真实机器人强化学习
=======================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/ur5e_arm.jpg
   :align: center
   :width: 80%

   Universal Robots UR5e 协作机器人臂，支持 RTDE 实时控制接口。

在 UR5e 6 自由度协作机械臂上运行 RLinf，通过实时数据交换（RTDE）接口进行控制。你将安装 UR RTDE 驱动、配置网络连接、设置目标末端位姿、收集演示数据并启动真实世界训练。

概述
----

在 UR5e 上训练真实世界操作策略，使用基于 TCP/IP 的 RTDE 控制。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      CNN 策略

   .. grid-item-card:: 算法
      :text-align: center

      SAC · RLPD

   .. grid-item-card:: 任务
      :text-align: center

      插销 · 抓取放置

   .. grid-item-card:: 硬件
      :text-align: center

      UR5e · RTDE · Robotiq 夹爪

| **你将完成：** 安装 ur_rtde → 配置网络 → 设置目标位姿 → 训练。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · UR5e 硬件 · Robotiq 或兼容夹爪 · ``ur_rtde`` 驱动。

任务
~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 24 24

   * - 任务
     - 配置 / 入口点
     - 描述
   * - 硬件检查
     - ``test_ur5e_env.py``
     - 验证 RTDE 连接、状态读取、运动、复位和夹爪命令。
   * - 数据收集
     - ``ur5e_teleop``
     - 收集空间鼠标遥操作演示数据。
   * - 训练
     - UR5e 真实世界配置
     - 在插销任务上使用目标位姿奖励进行训练。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 24

   * - 字段
     - 描述
   * - 观测
     - 相机帧加上来自 RTDE 的 UR5e 关节/TCP 状态。
   * - 动作
     - 6 自由度绝对关节位置（弧度）和夹爪命令。
   * - 奖励
     - 到 ``target_ee_pose`` 的稀疏或稠密笛卡尔距离。
   * - 提示
     - 环境配置中的任务描述文本。

硬件设置
--------

.. warning::

  确保控制节点和训练节点在同一局域网内。
  UR5e 机器人通过以太网使用 RTDE 协议在 30004 端口通信。

.. note::

   与需要专用 PLC 的工业机器人不同，UR5e 通过标准 TCP/IP 提供原生 RTDE 访问。
   控制节点不需要实时内核，但建议使用稳定的网络连接（< 2ms 延迟）。

安装
----

控制节点和训练/rollout 节点应设置不同的软件依赖。

机器人控制节点
~~~~~~~~~~~~~~

1. 安装
^^^^^^^

a. 克隆 RLinf 仓库
__________________

.. code:: bash

   # 中国大陆用户可以使用以下命令获得更快的下载速度：
   # git clone https://gh-proxy.com/github.com/RLinf/RLinf.git
   git clone https://github.com/RLinf/RLinf.git
   cd RLinf

b. 安装 RLinf 依赖
__________________

.. code:: bash

   # 中国大陆用户可以添加 `--use-mirror` 标志获得更快的下载速度。

   bash requirements/install.sh embodied --env ur5e
   source .venv/bin/activate

``--env ur5e`` extra 已经安装了 ``ur_rtde`` 驱动，它提供了使用实时数据交换（RTDE）协议与 Universal Robots 控制器通信的 Python 接口。如果需要单独（重新）安装：

.. code:: bash

   pip install ur-rtde

安装脚本还会运行 ``requirements/embodied/ur5e_install.sh``，用于安装保证 RTDE 链路稳定所需的系统级工具：网络/实时诊断工具（``rt-tests``、``ethtool``、``iputils-ping``）以及构建工具链（``build-essential``、``cmake``、``libboost-all-dev``）——后者仅在没有匹配当前平台的 ``ur_rtde`` 轮子、需要源码编译时作为后备使用。该步骤需要 ``sudo``；如果系统依赖已经就绪，可通过 ``--no-root`` 跳过。

**构建要求：** 常规路径无需构建（Linux x86_64 提供预构建轮子）。脚本安装的 C++17 工具链、CMake 和 Boost 仅在 pip 回退到 ``ur_rtde`` 源码编译时才需要。

**运行时依赖：** ``numpy``。

.. note::

   UR5e 必须运行 PolyScope 软件版本 3.4+ 才能支持 RTDE。
   在 PolyScope 界面的 **设置 → 系统 → 关于** 中检查机器人的软件版本。

2. 网络配置
^^^^^^^^^^^

a. 配置机器人网络
__________________

在 UR5e 示教器上：

1. 进入 **设置 → 系统 → 网络**。
2. 设置静态 IP 地址（例如 ``192.168.1.10``）。
3. 记下子网掩码（通常为 ``255.255.255.0``）。
4. 禁用 DHCP 以保持稳定性。

b. 配置控制节点网络
____________________

在控制节点（Linux 工作站）上：

.. code:: bash

   # 在与机器人相同的子网上设置静态 IP
   sudo ip addr add 192.168.1.100/24 dev eth0

   # 验证连接
   ping 192.168.1.10

你应该看到延迟 < 2ms 的成功 ping 响应。

c. 启用外部控制
________________

在 UR5e 示教器上：

1. 加载或创建一个包含 **External Control** URCap 节点的程序。
2. 配置 URCap 以接受来自控制节点 IP 的连接。
3. 启动程序以启用 RTDE 通信。

或者，在 PolyScope 5.0+ 中使用内置的 **远程控制** 功能。

3. 相机设置
^^^^^^^^^^^

a. 安装 RealSense SDK（可选）
______________________________

如果使用 Intel RealSense 相机：

.. code:: bash

   # Ubuntu 20.04 / 22.04
   sudo apt-get install -y librealsense2-dev librealsense2-utils
   pip install pyrealsense2

b. 安装 ZED SDK（可选）
________________________

如果使用 Stereolabs ZED 相机：

.. code:: bash

   # 从 https://www.stereolabs.com/developers/release/ 下载
   # 根据平台说明安装
   pip install pyzed

c. 验证相机连接
________________

.. code:: bash

   # RealSense
   realsense-viewer

   # ZED
   /usr/local/zed/tools/ZED_Explorer

4. 夹爪设置
^^^^^^^^^^^

a. Robotiq 2F-85（推荐）
_________________________

在 UR5e 上安装 Robotiq URCap：

1. 从 Robotiq 网站下载 Robotiq URCap。
2. 通过 PolyScope 安装：**设置 → 系统 → URCaps**。
3. 配置夹爪通信（通常为 RS-485 或 Modbus TCP）。

b. OnRobot RG2
______________

与 Robotiq 类似，安装 OnRobot URCap 并配置通信。

c. 自定义夹爪
_____________

对于自定义夹爪，在 ``ur5e_controller.py`` 的夹爪命令处理器中通过数字 I/O 或 Modbus 实现控制。

训练/Rollout GPU 节点
~~~~~~~~~~~~~~~~~~~~~

1. 安装
^^^^^^^

a. 克隆 RLinf 仓库
__________________

.. code:: bash

   git clone https://github.com/RLinf/RLinf.git
   cd RLinf

b. 安装 RLinf 依赖
__________________

.. code:: bash

   bash requirements/install.sh embodied
   source .venv/bin/activate

GPU 节点 **不需要** 安装 ``ur_rtde`` 驱动。

快速开始
--------

1. 硬件检查
~~~~~~~~~~~

验证 UR5e 控制器响应命令：

.. code:: bash

   cd RLinf/examples/embodiment
   python test_ur5e_env.py --robot_ip 192.168.1.10

你应该看到：

- RTDE 连接已建立
- 打印当前关节位置和 TCP 位姿
- 机器人执行小幅度关节轨迹
- 夹爪开合命令执行（如果已配置）

2. 配置训练
~~~~~~~~~~~

编辑 ``config/env/realworld_ur5e_peg_insertion.yaml``。``init_params`` 只保留
gym 的 ``id``（供 ``gym.make`` 使用）；所有机器人与任务参数都放在 ``override_cfg``
下，``UR5eEnv`` 会通过 ``UR5eRobotConfig(**override_cfg)`` 将其构造成
``UR5eRobotConfig``：

.. code:: yaml

   init_params:
     id: "UR5ePegInsertionEnv-v1"  # 已注册的环境 id，请勿修改
     num_envs: null

   override_cfg:
     robot_ip: "192.168.1.10"  # 你的 UR5e IP
     camera_serials: ["123456"]  # RealSense 序列号
     camera_type: "realsense"
     target_ee_pose: [0.3, 0.0, 0.3, -3.14, 0.0, 0.0]  # [x, y, z, rx, ry, rz]
     reset_joint_qpos: [-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]
     task_description: "ur5e peg insertion"

.. note::

   只有 ``init_params.id`` 会被传给 ``gym.make``。直接写在 ``init_params`` 下的
   机器人参数会被静默忽略——它们必须放在 ``override_cfg`` 下才能传到
   ``UR5eRobotConfig``。任务 id ``UR5ePegInsertionEnv-v1`` 注册在
   ``rlinf/envs/realworld/ur5e/tasks/__init__.py`` 中。

更新 ``config/realworld_ur5e_sac_cnn.yaml`` 集群部分：

.. code:: yaml

   cluster:
     num_nodes: 2
     node_groups:
       - name: gpu_train
         num_nodes: 1
         resources: {gpu: 1.0}
       - name: robot_control
         num_nodes: 1
         resources: {ur5e: 1.0}

3. 启动训练
~~~~~~~~~~~

a. 启动 Ray 集群
________________

**GPU 节点（rank 0，头节点）：**

.. code:: bash

   export RLINF_NODE_RANK=0
   ray start --head --port=6379 --node-ip-address=<gpu_node_ip>

**机器人控制节点（rank 1）：**

.. code:: bash

   export RLINF_NODE_RANK=1
   ray start --address='<gpu_node_ip>:6379'

验证：

.. code:: bash

   ray status

b. 运行训练脚本
_______________

在 **GPU 节点** 上：

.. code:: bash

   cd RLinf/examples/embodiment
   python train_embodied_agent.py --config-name realworld_ur5e_sac_cnn

训练日志和检查点将保存到 ``outputs/realworld_ur5e_sac/``。

4. 监控进度
~~~~~~~~~~~

.. code:: bash

   tensorboard --logdir outputs/realworld_ur5e_sac/

打开 ``http://localhost:6006`` 查看训练曲线。

评估
----

训练后，评估策略：

.. code:: bash

   python train_embodied_agent.py --config-name realworld_ur5e_sac_cnn \
       runner.mode=eval \
       actor.model.model_path=outputs/realworld_ur5e_sac/<run>/checkpoints/model_1000.pt

机器人将执行学习到的策略多个回合并报告成功率。

故障排除
--------

RTDE 连接失败
~~~~~~~~~~~~~

- 验证网络连接：``ping <robot_ip>``
- 确保机器人程序正在运行且已启用外部控制
- 检查控制器和机器人的防火墙设置
- 验证 PolyScope 软件版本支持 RTDE（3.4+）

控制循环缓慢
~~~~~~~~~~~~

- 检查网络延迟：``ping -c 100 <robot_ip>``
- 禁用 WiFi 并使用有线以太网
- 如果延迟 > 5ms，降低配置中的 ``control_frequency``

夹爪无响应
~~~~~~~~~~

- 验证夹爪 URCap 已安装并配置
- 检查夹爪通信（RS-485、Modbus TCP 或数字 I/O）
- 首先通过 PolyScope 手动控制测试夹爪
- 根据你的硬件更新 ``ur5e_controller.py`` 的夹爪命令处理器

机器人运动不稳定
~~~~~~~~~~~~~~~~

- 检查关节限制配置是否与你的 UR5e 型号匹配
- 验证 ``target_ee_pose`` 在工作空间内
- 降低 ``step_frequency`` 以实现更平滑的运动
- 在 PolyScope 中启用保护性停止以确保安全

参考资料
--------

- UR5e 技术规格：https://www.universal-robots.com/products/ur5-robot/
- RTDE 指南：https://www.universal-robots.com/articles/ur/interface-communication/real-time-data-exchange-rtde-guide/
- ur_rtde 文档：https://sdurobotics.gitlab.io/ur_rtde/
- Robotiq 夹爪集成：https://robotiq.com/support
