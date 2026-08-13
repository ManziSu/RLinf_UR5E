Real-World RL with UR5e
=======================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/ur5e_arm.jpg
   :align: center
   :width: 80%

   Universal Robots UR5e collaborative robot arm with RTDE control interface.

Run RLinf on a UR5e 6-DOF collaborative robot arm over the Real-Time Data Exchange (RTDE) interface. You will install the UR RTDE driver, configure network connection, set a target end-effector pose, collect demonstrations, and launch real-world training.

Overview
--------

Train a real-world manipulation policy on UR5e with TCP/IP-based RTDE control.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      CNN policy

   .. grid-item-card:: Algorithms
      :text-align: center

      SAC · RLPD

   .. grid-item-card:: Tasks
      :text-align: center

      Peg insertion · Pick & Place

   .. grid-item-card:: Hardware
      :text-align: center

      UR5e · RTDE · Robotiq gripper

| **You'll do:** install ur_rtde → configure network → set target pose → train.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · UR5e hardware · Robotiq or compatible gripper · ``ur_rtde`` driver.

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 24 24

   * - Task
     - Config / entry point
     - Description
   * - Hardware check
     - ``test_ur5e_env.py``
     - Verify RTDE connection, state reads, motion, reset, and gripper commands.
   * - Data collection
     - ``ur5e_teleop``
     - Collect spacemouse teleoperation demonstrations.
   * - Training
     - UR5e real-world config
     - Train on the peg-insertion task with target-pose reward.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 24

   * - Field
     - Description
   * - Observation
     - Camera frames plus UR5e joint/TCP state from RTDE.
   * - Action
     - 6-DOF absolute joint positions (rad) with gripper command.
   * - Reward
     - Sparse or dense Cartesian distance to ``target_ee_pose``.
   * - Prompt
     - Task description text in the env config.

Hardware Setup
--------------

.. warning::

  Ensure the controller node and the training node are in the same local network.
  The UR5e robot communicates via Ethernet using the RTDE protocol on port 30004.

.. note::

   Unlike industrial robots requiring dedicated PLCs, the UR5e provides native
   RTDE access over standard TCP/IP. No real-time kernel is required on the
   control node, but a stable network connection (< 2ms latency) is recommended.

Installation
------------

The controller node and the training/rollout node(s) should be set up with different software dependencies.

Robot Controller Node
~~~~~~~~~~~~~~~~~~~~~~

1. Installation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

a. Clone RLinf Repository
__________________________

.. code:: bash

   # For mainland China users, you can use the following for better download speed:
   # git clone https://gh-proxy.com/github.com/RLinf/RLinf.git
   git clone https://github.com/RLinf/RLinf.git
   cd RLinf

b. Install RLinf Dependencies
________________________________

.. code:: bash

   # For mainland China users, you can add the `--use-mirror` flag for better download speed.

   bash requirements/install.sh embodied --env ur5e
   source .venv/bin/activate

The ``--env ur5e`` extra already installs the ``ur_rtde`` driver, which provides
the Python interface for communicating with Universal Robots controllers using
the Real-Time Data Exchange (RTDE) protocol. If you need to (re)install it
standalone:

.. code:: bash

   pip install ur-rtde

The installer also runs ``requirements/embodied/ur5e_install.sh``, which
installs the system-level tooling for a stable RTDE link: network/real-time
diagnostics (``rt-tests``, ``ethtool``, ``iputils-ping``) and the build
toolchain (``build-essential``, ``cmake``, ``libboost-all-dev``) used only as a
source-build fallback when no ``ur_rtde`` wheel matches your platform. This step
needs ``sudo``; pass ``--no-root`` to skip it if the system packages are already
present.

**Build requirements**: None for the common path (pre-built wheels available on
Linux x86_64). The C++17 toolchain, CMake and Boost installed by the script are
only needed if pip falls back to a source build of ``ur_rtde``.

**Runtime dependencies**: ``numpy``.

.. note::

   The UR5e must be running PolyScope software version 3.4+ for RTDE support.
   Check your robot's software version in the PolyScope interface under
   **Settings → System → About**.

2. Network Configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^

a. Configure Robot Network
___________________________

On the UR5e teach pendant:

1. Go to **Settings → System → Network**.
2. Set a static IP address (e.g., ``192.168.1.10``).
3. Note the subnet mask (typically ``255.255.255.0``).
4. Ensure DHCP is disabled for stability.

b. Configure Controller Node Network
______________________________________

On the controller node (Linux workstation):

.. code:: bash

   # Set static IP on the same subnet as the robot
   sudo ip addr add 192.168.1.100/24 dev eth0

   # Verify connectivity
   ping 192.168.1.10

You should see successful ping responses with < 2ms latency.

c. Enable External Control
____________________________

On the UR5e teach pendant:

1. Load or create a program with an **External Control** URCap node.
2. Configure the URCap to accept connections from the controller node IP.
3. Start the program to enable RTDE communication.

Alternatively, use the built-in **Remote Control** feature in PolyScope 5.0+.

3. Camera Setup
^^^^^^^^^^^^^^^^^^^^^^^^^^^

a. Install RealSense SDK (Optional)
____________________________________

If using Intel RealSense cameras:

.. code:: bash

   # Ubuntu 20.04 / 22.04
   sudo apt-get install -y librealsense2-dev librealsense2-utils
   pip install pyrealsense2

b. Install ZED SDK (Optional)
______________________________

If using Stereolabs ZED cameras:

.. code:: bash

   # Download from https://www.stereolabs.com/developers/release/
   # Install according to platform instructions
   pip install pyzed

c. Verify Camera Connection
____________________________

.. code:: bash

   # RealSense
   realsense-viewer

   # ZED
   /usr/local/zed/tools/ZED_Explorer

4. Gripper Setup
^^^^^^^^^^^^^^^^^^^^^^^^^^^

a. Robotiq 2F-85 (Recommended)
________________________________

Install the Robotiq URCap on the UR5e:

1. Download the Robotiq URCap from the Robotiq website.
2. Install via PolyScope: **Settings → System → URCaps**.
3. Configure gripper communication (typically RS-485 or Modbus TCP).

b. OnRobot RG2
________________________________

Similar to Robotiq, install the OnRobot URCap and configure communication.

c. Custom Gripper
________________________________

For custom grippers, implement control via digital I/O or Modbus in the
``ur5e_controller.py`` gripper command handler.

Training/Rollout GPU Node
~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Installation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

a. Clone RLinf Repository
__________________________

.. code:: bash

   git clone https://github.com/RLinf/RLinf.git
   cd RLinf

b. Install RLinf Dependencies
________________________________

.. code:: bash

   bash requirements/install.sh embodied
   source .venv/bin/activate

The GPU node does **not** need the ``ur_rtde`` driver installed.

Quick Start
-----------

1. Hardware Check
~~~~~~~~~~~~~~~~~

Verify the UR5e controller responds to commands:

.. code:: bash

   cd RLinf/examples/embodiment
   python test_ur5e_env.py --robot_ip 192.168.1.10

You should see:

- RTDE connection established
- Current joint positions and TCP pose printed
- Robot moves through a small joint trajectory
- Gripper open/close commands execute (if configured)

2. Configure Training
~~~~~~~~~~~~~~~~~~~~~

Edit ``config/env/realworld_ur5e_peg_insertion.yaml``. ``init_params`` only
carries the gym ``id`` (used by ``gym.make``); all robot and task parameters go
under ``override_cfg``, which ``UR5eEnv`` unpacks into a ``UR5eRobotConfig`` via
``UR5eRobotConfig(**override_cfg)``:

.. code:: yaml

   init_params:
     id: "UR5ePegInsertionEnv-v1"  # registered env id, do not change
     num_envs: null

   override_cfg:
     robot_ip: "192.168.1.10"  # Your UR5e IP
     camera_serials: ["123456"]  # RealSense serial numbers
     camera_type: "realsense"
     target_ee_pose: [0.3, 0.0, 0.3, -3.14, 0.0, 0.0]  # [x, y, z, rx, ry, rz]
     reset_joint_qpos: [-1.57, -1.57, 1.57, -1.57, -1.57, 0.0]
     task_description: "ur5e peg insertion"

.. note::

   Only ``init_params.id`` is passed to ``gym.make``. Any robot parameter placed
   directly under ``init_params`` is silently ignored — it must live under
   ``override_cfg`` to reach ``UR5eRobotConfig``. The task id
   ``UR5ePegInsertionEnv-v1`` is registered in
   ``rlinf/envs/realworld/ur5e/tasks/__init__.py``.

Update ``config/realworld_ur5e_sac_cnn.yaml`` cluster section:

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

3. Launch Training
~~~~~~~~~~~~~~~~~~

a. Start Ray Cluster
____________________

**GPU node (rank 0, head):**

.. code:: bash

   export RLINF_NODE_RANK=0
   ray start --head --port=6379 --node-ip-address=<gpu_node_ip>

**Robot control node (rank 1):**

.. code:: bash

   export RLINF_NODE_RANK=1
   ray start --address='<gpu_node_ip>:6379'

Verify with:

.. code:: bash

   ray status

b. Run Training Script
______________________

On the **GPU node**:

.. code:: bash

   cd RLinf/examples/embodiment
   python train_embodied_agent.py --config-name realworld_ur5e_sac_cnn

Training logs and checkpoints will be saved to ``outputs/realworld_ur5e_sac/``.

4. Monitor Progress
~~~~~~~~~~~~~~~~~~~

.. code:: bash

   tensorboard --logdir outputs/realworld_ur5e_sac/

Open ``http://localhost:6006`` to view training curves.

Evaluation
----------

After training, evaluate the policy:

.. code:: bash

   python train_embodied_agent.py --config-name realworld_ur5e_sac_cnn \
       runner.mode=eval \
       actor.model.model_path=outputs/realworld_ur5e_sac/<run>/checkpoints/model_1000.pt

The robot will execute the learned policy for multiple episodes and report success rate.

Troubleshooting
---------------

RTDE Connection Failed
~~~~~~~~~~~~~~~~~~~~~~

- Verify network connectivity: ``ping <robot_ip>``
- Ensure the robot program is running and External Control is enabled
- Check firewall settings on both controller and robot
- Verify PolyScope software version supports RTDE (3.4+)

Slow Control Loop
~~~~~~~~~~~~~~~~~

- Check network latency: ``ping -c 100 <robot_ip>``
- Disable WiFi and use wired Ethernet
- Reduce ``control_frequency`` in config if latency > 5ms

Gripper Not Responding
~~~~~~~~~~~~~~~~~~~~~~~

- Verify gripper URCap is installed and configured
- Check gripper communication (RS-485, Modbus TCP, or digital I/O)
- Test gripper via PolyScope manual control first
- Update ``ur5e_controller.py`` gripper command handler for your hardware

Robot Moves Erratically
~~~~~~~~~~~~~~~~~~~~~~~~

- Check joint limit configuration matches your UR5e variant
- Verify ``target_ee_pose`` is within workspace
- Reduce ``step_frequency`` to allow smoother motion
- Enable protective stop in PolyScope for safety

References
----------

- UR5e Technical Specifications: https://www.universal-robots.com/products/ur5-robot/
- RTDE Guide: https://www.universal-robots.com/articles/ur/interface-communication/real-time-data-exchange-rtde-guide/
- ur_rtde Documentation: https://sdurobotics.gitlab.io/ur_rtde/
- Robotiq Gripper Integration: https://robotiq.com/support
