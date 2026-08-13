# 阶段 2:UR5e 演示数据采集 + 归一化统计(操作手册)

本文档是阶段 2 的可执行操作手册。软件侧的配置与兼容性问题已在本阶段修复
完毕;实际"采集"这一步需要真机 + SpaceMouse + 相机在场,由你在硬件端执行。

---

## 前置条件

- 阶段 1 已完成(UR5e wrapper 栈 + SpaceMouse→IK 遥操作 + Robotiq 夹爪已接入)。
- 硬件就绪:UR5e 已连网并启用 External Control / Remote Control;RealSense(或 ZED)
  相机已连接;Robotiq 2F-85 已通过 USB-RS485 接好;SpaceMouse 已插入控制节点。
- 在**控制节点**(连真机的那台 Linux 机器)的项目虚拟环境里运行(`ur_rtde`、
  `pyspacemouse`、`pymodbus`、`gymnasium` 等依赖在此环境)。

---

## 本阶段已修复/确认的软件问题

调查采集链路(`collect_real_data.py` → `CollectEpisode` → LeRobot 写盘)后,发现并
修正了以下问题:

1. **采集配置用错了 episode 控制机制。**
   原 `realworld_collect_data_ur5e.yaml` 设了 `manual_episode_control_only: True`,
   但这条路径依赖 `LeaderFollowerKeyboardIntervention`,而后者需要 base env 提供
   `_keyboard` / `control_mode` / `set_keyboard_event_callback` 等一整套
   leader-follower 接口(dosw1 / dual-franka 才有),**UR5e 完全没有**。结果会导致
   采集永远存不了数据。
   **已修正**:改用 `keyboard_reward_wrapper: start_end`(`KeyboardStartEndWrapper`),
   通过脚踏板 `a`(开始/中止)、`c`(成功结束)控制录制边界,产生
   `collect_real_data.py` 实际消费的 `keyboard_event` / `keyboard_phase`。

2. **LeRobot 字段映射已验证兼容 UR5e。**
   `CollectEpisode._extract_obs_image_state` 读取 `states`(→ `state`)和
   `main_images`(→ `image`),正是 `RealWorldEnv._wrap_obs` 为 UR5e 产出的键。因此:
   - `state` = 25 维(字母序拼接:gripper_position, joint_positions,
     joint_velocities, tcp_pose, tcp_velocity)
   - `actions` = 7 维(6 关节 + 夹爪)
   - `image` = `wrist_0` 相机帧
   - 遥操作时 `intervene_action` 会覆盖记录的动作(`intervene_flag` 为真时)。

3. **夹爪端口。**
   采集配置新增 `gripper_port`(默认 null)。要录到非常量的夹爪 proprio 通道并真实
   开合夹爪,需设为实际串口(如 `/dev/ttyUSB0`)。

---

## 步骤 1:准备采集配置

编辑 [examples/embodiment/config/realworld_collect_data_ur5e.yaml](examples/embodiment/config/realworld_collect_data_ur5e.yaml),
按你的硬件填入:

```yaml
cluster:
  node_groups:
    - label: ur5e
      hardware:
        type: UR5e
        configs:
          - robot_ip: "192.168.1.10"     # 你的 UR5e IP
            camera_serials: ["<相机序列号>"]  # RealSense 序列号
            camera_type: "realsense"

runner:
  num_data_episodes: 50   # 目标成功采集数量

env:
  eval:
    use_spacemouse: True
    keyboard_reward_wrapper: start_end   # 脚踏板控制录制边界(已修正)
    override_cfg:
      gripper_port: "/dev/ttyUSB0"       # Robotiq 串口;无夹爪则保持 null
      target_ee_pose: [0.3, 0.0, 0.3, -3.14, 0.0, 0.0]  # 你的任务目标位姿
    spacemouse:
      pos_scale: 0.01    # SpaceMouse 平移灵敏度(m/步),插销任务宜小
      rot_scale: 0.02    # SpaceMouse 旋转灵敏度(rad/步)
    data_collection:
      export_format: "lerobot"
      robot_type: "ur5e"
      only_success: True
      fps: 10
```

> **`HF_LEROBOT_HOME`**:导出的 LeRobot 数据集会写到
> `${runner.logger.log_path}/collected_data`。阶段 3 计算 norm stats 时,需要数据集
> 位于 `HF_LEROBOT_HOME` 下,或直接传本地路径。建议提前
> `export HF_LEROBOT_HOME=/path/to/lerobot_root`,并把采集产物放到
> `${HF_LEROBOT_HOME}/<repo_id>` 下(或采集后移动/软链过去)。

---

## 步骤 2:遥操作采集

```bash
cd RLinf/examples/embodiment
bash collect_data.sh realworld_collect_data_ur5e
```

采集时的脚踏板操作(`KeyboardStartEndWrapper`):

| 键 | 阶段 | 作用 |
|---|---|---|
| `a` | 待录 | 在当前位姿**开始**一段录制 |
| `a` | 录制中 | **中止**当前段(丢弃,不复位机械臂) |
| `c` | 录制中 | 以 reward=1 **成功结束**,该 episode 被保存 |

SpaceMouse 操作:
- 平移/旋转 SpaceMouse → 经 IK 映射为关节目标,机械臂随动。
- 左键关夹爪,右键开夹爪。
- SpaceMouse 静止 0.5s 后,控制权交还策略动作(采集时策略动作为零,即静止)。

采集流程建议:
- 每条:`a` 开始 → SpaceMouse 引导机械臂完成插销 → 到位后 `c` 结束保存。
- 手抖/失败:`a` 中止,重来。
- 采集 50~200 条平滑、一致成功的轨迹。
- `only_success: True` + `start_end` 下,只有按 `c` 结束的段会被保存。
- `resume: True` 支持断点续采,目标数量满了自动停。

采集产物:
```
${log_path}/collected_data/
  data/<...>/episode_*.parquet
  meta/info.json
  meta/...
```

---

## 步骤 3:把数据集放到 HF_LEROBOT_HOME 并起个 repo_id

norm stats 脚本按 `repo_id` 在 `HF_LEROBOT_HOME` 下查找数据集。约定一个 repo_id,
例如 `ur5e_peg_insertion_rlt_stage1`,并让数据集根目录(直接含 `data/` 和 `meta/`)
位于 `${HF_LEROBOT_HOME}/ur5e_peg_insertion_rlt_stage1`。

```bash
export HF_LEROBOT_HOME=/path/to/lerobot_root
# 若采集时没直接写到该位置,移动或软链过去:
mkdir -p ${HF_LEROBOT_HOME}
mv ${log_path}/collected_data ${HF_LEROBOT_HOME}/ur5e_peg_insertion_rlt_stage1
```

> 这个 `repo_id` 必须在阶段 3 的 Stage1 / Stage2 配置里保持一致
> (`openpi_data.repo_id`),因为它同时充当 norm stats 的 asset id。

---

## 步骤 4:计算归一化统计

`toolkits/lerobot/calculate_norm_stats.py` 用 `tyro`,参数为 `--config-name` 和
`--repo-id`,对 `["state", "actions"]` 累计统计,写到 `config.assets_dirs / repo_id`。

```bash
export HF_LEROBOT_HOME=/path/to/lerobot_root
python toolkits/lerobot/calculate_norm_stats.py \
    --config-name pi05_franka_state \
    --repo-id ur5e_peg_insertion_rlt_stage1
```

关于 `--config-name`:
- **复用 `pi05_franka_state`**(推荐先走通):它用的是
  `LeRobotFrankaEEDataConfig`,对 state 维度无断言(维度无关),能直接吃 UR5e 的
  25 维 state + 7 维 action。
- 或在阶段 3 新增一个 `pi05_ur5e_state` 条目再用(可选,见阶段 3 计划)。

产物:`${assets_dirs}/ur5e_peg_insertion_rlt_stage1/norm_stats.json`。记下这个路径,
阶段 3 的 Stage1 / Stage2 会用 `openpi_data.norm_stats_path` 显式指向它。

---

## 阶段 2 完成判据(交付物)

- [ ] `realworld_collect_data_ur5e.yaml` 已按你的硬件填好(IP / 相机 / 夹爪串口 /
      目标位姿)。**(配置骨架已修正,待填硬件参数)**
- [ ] 采集到 50~200 条 UR5e 插销演示,LeRobot 格式,含 25 维 state、7 维 action、
      `wrist_0` 图像。
- [ ] 数据集置于 `${HF_LEROBOT_HOME}/<repo_id>`,`repo_id` 已确定。
- [ ] `norm_stats.json` 计算完成,路径已记录。

---

## 常见问题排查

| 现象 | 排查 |
|---|---|
| 采集不保存任何 episode | 确认用的是 `keyboard_reward_wrapper: start_end`(不是 `manual_episode_control_only`);确认脚踏板/键盘 `c` 键被 `KeyboardListener` 收到 |
| 机械臂对 SpaceMouse 无响应 | 确认 `use_spacemouse: True`、`is_dummy: False`、SpaceMouse 已被 `pyspacemouse` 打开;IK 无解时会保持当前关节不动(看日志 "IK call failed") |
| 夹爪不动 / proprio[0] 恒定 | 确认 `gripper_port` 已设为真实串口且 `enable_gripper: True`;看日志是否 "Robotiq gripper ready" |
| norm stats 报找不到数据集 | 确认 `HF_LEROBOT_HOME` 已 export,且 `${HF_LEROBOT_HOME}/<repo_id>/meta/info.json` 存在 |
| state 维度不是 25 | 确认没有误加 Franka 的 `Quat2EulerWrapper`(UR5e 不应有);`states` 由 `_wrap_obs` 按字母序拼接 |

---

## 与阶段 3 的衔接

阶段 2 产出两样东西喂给阶段 3:
1. LeRobot 演示数据集(`${HF_LEROBOT_HOME}/<repo_id>`)→ Stage1 SFT 的
   `data.train_data_paths`。
2. `norm_stats.json` → Stage1 / Stage2 的 `openpi_data.norm_stats_path`。

阶段 3 关键维度(来自本仓库调研):`action_dim: 7`、`proprio_dim: 25`、
`ref_num_action_chunks` 必须等于 Stage1 的 `action_horizon`。详见
[ur5e_rlt_reproduction_plan_zh.md](ur5e_rlt_reproduction_plan_zh.md) 阶段 3。
