# UR5E末端位姿增量控制改造计划

## 当前状态分析

### 现有控制方式
当前UR5E环境使用**绝对关节位置控制**：
- **动作空间**: `[q1, q2, q3, q4, q5, q6, gripper]` (7维)
- **控制逻辑**: 在 `ur5e_env.py` 的 `step()` 方法中：
  ```python
  target_q = action[:6]  # 直接使用动作中的绝对关节角度
  self._controller.set_target_joint_positions(target_q)
  ```
- **底层实现**: `ur5e_controller.py` 通过RTDE接口发送绝对关节位置到机器人

### 对比：Franka环境的增量控制
Franka环境已经实现了**末端位姿增量控制**：
- **动作空间**: `[dx, dy, dz, drx, dry, drz, gripper]` (7维)
- **控制逻辑** (franka_env.py:328-340):
  ```python
  xyz_delta = action[:3]
  self.next_position = self._franka_state.tcp_pose.copy()
  self.next_position[:3] = self._franka_state.tcp_pose[:3] + xyz_delta * action_scale[0]
  # 姿态增量通过旋转合成
  ```

### 关键区别
1. **Franka**: 动作是增量 → 在当前TCP位姿基础上叠加 → 直接控制TCP
2. **UR5E**: 动作是绝对关节角度 → 直接发送到关节控制器

## 改造目标

将UR5E从**绝对关节位置控制**改为**末端位姿增量控制**，使其与Franka保持一致：
- 动作输入：`[dx, dy, dz, drx, dry, drz, gripper]`
- 在环境内部完成：当前TCP位姿 + 增量 → 目标TCP位姿 → IK → 关节角度 → 发送到控制器

## 实施方案

### 方案选择：在环境层增量控制 + IK求解

**优势**：
- 与Franka架构一致，便于统一训练流程
- 控制器层保持不变，只修改环境层
- IK求解已有现成接口（`ur5e_controller.compute_ik`）
- SpaceMouse遥操作已经实现了类似逻辑（可参考）

**参考实现**：`ur5e_spacemouse_intervention.py` 已经实现了：
- 读取当前TCP位姿
- 应用Cartesian增量
- 通过IK求解关节角度
- 发送关节命令

### 需要修改的文件

#### 1. **核心修改**: `rlinf/envs/realworld/ur5e/ur5e_env.py`

**修改点A: 配置类增加控制模式选项**
```python
@dataclass
class UR5eRobotConfig:
    # 新增字段
    action_mode: str = "delta_pose"  # "joint" | "delta_pose"
    pose_action_scale: np.ndarray = field(
        default_factory=lambda: np.array([0.05, 0.05, 0.05, 0.1, 0.1, 0.1])
    )  # [x, y, z, rx, ry, rz] 每步最大增量 (m, rad)
```

**修改点B: 初始化动作空间**
```python
def _init_action_obs_spaces(self):
    if self.config.action_mode == "delta_pose":
        # 增量位姿控制：[dx, dy, dz, drx, dry, drz, gripper]
        low = np.concatenate([[-1.0] * 6, [-1.0]])
        high = np.concatenate([[1.0] * 6, [1.0]])
    elif self.config.action_mode == "joint":
        # 绝对关节控制（原有方式）
        low = np.concatenate([self.config.joint_limit_low, [-1.0]])
        high = np.concatenate([self.config.joint_limit_high, [1.0]])
    else:
        raise ValueError(f"Unknown action_mode: {self.config.action_mode}")
    
    self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
    # ... 其余代码保持不变
```

**修改点C: step方法核心逻辑重写**
```python
def step(self, action):
    if self.config.is_dummy:
        return self._get_dummy_obs(), 0.0, False, False, {}

    if self.config.action_mode == "delta_pose":
        # 增量位姿控制路径
        target_q, gripper_cmd = self._delta_pose_to_joint(action)
        if target_q is None:
            # IK无解，保持当前位置
            target_q = self._state.joint_positions
    elif self.config.action_mode == "joint":
        # 绝对关节控制路径（原有逻辑）
        target_q = action[:6].astype(np.float64)
        gripper_cmd = action[6]
        target_q = np.clip(
            target_q, self.config.joint_limit_low, self.config.joint_limit_high
        )
    else:
        raise ValueError(f"Unknown action_mode: {self.config.action_mode}")

    # 发送控制命令（两种模式共用）
    self._controller.set_target_joint_positions(target_q).wait()
    
    # Gripper控制（保持不变）
    gripper_state = 1 if gripper_cmd > self.config.binary_gripper_threshold else 0
    if gripper_state != self._prev_gripper_state:
        self._controller.set_gripper_command(float(gripper_state)).wait()
        self._prev_gripper_state = gripper_state

    # 频率限制
    time.sleep(1.0 / self.config.step_frequency)

    # 更新状态
    self._state = self._controller.get_state().wait()[0]
    self._num_steps += 1

    # 计算奖励
    reward, success = self._compute_reward()

    # 检查终止条件
    truncated = self._num_steps >= self.config.max_num_steps
    terminated = success

    obs = self._get_obs()
    info = {"success": success, "is_success": success}

    return obs, reward, terminated, truncated, info
```

**修改点D: 新增增量位姿转关节角度方法**
```python
def _delta_pose_to_joint(self, action: np.ndarray) -> tuple[np.ndarray, float]:
    """将增量位姿动作转换为目标关节角度。
    
    Args:
        action: [dx, dy, dz, drx, dry, drz, gripper] 归一化增量
    
    Returns:
        (target_q, gripper_cmd): 目标关节角度和夹爪命令
    """
    # 解析动作
    delta_pose_normalized = action[:6].astype(np.float64)
    gripper_cmd = action[6]
    
    # 缩放到实际增量
    delta_pose = delta_pose_normalized * self.config.pose_action_scale
    
    # 获取当前TCP位姿
    current_tcp_pose = self._state.tcp_pose.copy()
    
    # 计算目标TCP位姿（位置增量）
    target_tcp_pose = current_tcp_pose.copy()
    target_tcp_pose[:3] += delta_pose[:3]
    
    # 姿态增量合成（轴角表示）
    current_rot = R.from_rotvec(current_tcp_pose[3:6])
    delta_rot = R.from_rotvec(delta_pose[3:6])
    target_rot = delta_rot * current_rot  # 在基座坐标系中合成
    target_tcp_pose[3:6] = target_rot.as_rotvec()
    
    # 工作空间限制（如果配置了）
    if hasattr(self.config, 'ee_pose_limit_min') and hasattr(self.config, 'ee_pose_limit_max'):
        target_tcp_pose[:3] = np.clip(
            target_tcp_pose[:3],
            self.config.ee_pose_limit_min[:3],
            self.config.ee_pose_limit_max[:3]
        )
    
    # IK求解
    q_current = self._state.joint_positions
    q_target = self._controller.compute_ik(target_tcp_pose, q_current).wait()[0]
    
    if q_target is None:
        # IK无解时的处理：记录警告并保持当前位置
        self._logger.warning(
            f"IK failed for target pose {target_tcp_pose}. "
            "Holding current joint positions."
        )
        q_target = q_current
    else:
        # 关节限位
        q_target = np.clip(
            q_target, self.config.joint_limit_low, self.config.joint_limit_high
        )
    
    return q_target, gripper_cmd
```

#### 2. **配置文件修改**: `examples/embodiment/config/env/realworld_ur5e_peg_insertion.yaml`

```yaml
override_cfg:
  # ... 保留原有字段 ...
  
  # 新增控制模式配置
  action_mode: "delta_pose"  # "joint" | "delta_pose"
  pose_action_scale: [0.05, 0.05, 0.05, 0.1, 0.1, 0.1]  # [m, m, m, rad, rad, rad]
  
  # 可选：工作空间限制
  ee_pose_limit_min: [0.2, -0.5, 0.0, -3.14, -3.14, -3.14]
  ee_pose_limit_max: [0.8, 0.5, 0.6, 3.14, 3.14, 3.14]
```

#### 3. **SpaceMouse遥操作适配**: `rlinf/envs/realworld/common/wrappers/ur5e_spacemouse_intervention.py`

当前该文件自己实现了IK映射，在增量位姿控制模式下可以简化：
- **delta_pose模式**: SpaceMouse直接输出增量，无需再调用IK
- **joint模式**: 保持现有逻辑

```python
def _teleop_action(self, policy_action: np.ndarray):
    expert_a, buttons = self.expert.get_action()
    # ... 按钮处理逻辑 ...
    
    if time.time() - self.last_intervene >= self.intervene_hold_s:
        return policy_action, False
    
    # 获取环境的控制模式
    action_mode = self.get_wrapper_attr("config").action_mode
    
    if action_mode == "delta_pose":
        # 增量位姿模式：直接输出SpaceMouse增量（已归一化）
        lin_vel = expert_a[:3]
        ang_vel = expert_a[3:6]
        action = np.concatenate([
            lin_vel.astype(np.float32),
            ang_vel.astype(np.float32),
            [np.float32(self.gripper_action)]
        ])
        return action, True
    
    elif action_mode == "joint":
        # 关节模式：保持现有IK映射逻辑
        state = self._current_state()
        tcp_pose = np.asarray(state.tcp_pose, dtype=np.float64)
        q_cur = np.asarray(state.joint_positions, dtype=np.float64)
        
        lin_vel = expert_a[:3]
        ang_vel = expert_a[3:6]
        target_pose = self._integrate_pose(tcp_pose, lin_vel, ang_vel)
        
        q_target = self._controller().compute_ik(target_pose, q_cur).wait()[0]
        if q_target is None:
            q_target = q_cur
        
        action = np.concatenate([
            np.asarray(q_target, dtype=np.float32),
            [np.float32(self.gripper_action)]
        ])
        return action, True
    
    else:
        raise ValueError(f"Unknown action_mode: {action_mode}")
```

#### 4. **测试脚本修改**: `examples/embodiment/test_ur5e_env.py`

添加增量控制测试：
```python
def test_delta_pose_control():
    """测试增量位姿控制模式"""
    config = UR5eRobotConfig(
        robot_ip=args.robot_ip,
        camera_serials=[],
        control_frequency=500.0,
        enable_gripper=True,
        gripper_type="robotiq_2f85",
        enable_camera_player=False,
        is_dummy=args.dummy,
        action_mode="delta_pose",  # 启用增量位姿控制
        pose_action_scale=np.array([0.02, 0.02, 0.02, 0.05, 0.05, 0.05]),
    )
    
    env = UR5eEnv(config=config, worker_info=None, hardware_info=None, env_idx=0)
    obs, info = env.reset()
    
    print("\nTesting delta pose control...")
    print("  Sending small TCP increments...")
    
    for i in range(10):
        # 发送小的增量动作 [dx, dy, dz, drx, dry, drz, gripper]
        delta_action = np.array([
            0.1,   # +x 方向小步
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0    # 夹爪保持
        ])
        obs, reward, terminated, truncated, info = env.step(delta_action)
        print(f"  Step {i+1}: TCP pose = {obs['state']['tcp_pose']}")
        time.sleep(0.2)
    
    env.close()
```

#### 5. **子任务环境**: `rlinf/envs/realworld/ur5e/tasks/peg_insertion_env.py`

无需修改，因为它只重写了 `go_to_rest()` 方法，不涉及动作处理。

### 向后兼容性

通过 `action_mode` 配置字段保持向后兼容：
- `action_mode: "joint"`: 保持原有绝对关节控制
- `action_mode: "delta_pose"`: 启用新的增量位姿控制

现有数据集和配置文件不受影响（默认或显式设置为"joint"即可）。

## 实施步骤

1. ✅ **理解现有架构**（已完成）
   - 分析UR5E当前控制流程
   - 对比Franka增量控制实现
   - 识别需要修改的文件

2. **修改核心环境** (`ur5e_env.py`)
   - 添加配置字段
   - 修改动作空间初始化
   - 实现 `_delta_pose_to_joint()` 方法
   - 重构 `step()` 方法支持双模式

3. **更新配置文件**
   - 在YAML中添加 `action_mode` 和 `pose_action_scale` 字段

4. **适配SpaceMouse包装器**
   - 根据 `action_mode` 选择映射逻辑

5. **编写测试脚本**
   - 添加增量控制测试用例
   - 验证IK求解的稳定性

6. **测试验证**
   - Dummy模式测试（无硬件）
   - 真实硬件测试（如果有）
   - 对比两种模式的行为

7. **文档更新**
   - 更新使用说明
   - 添加配置示例

## 技术细节

### IK求解注意事项
1. **种子点**: 使用当前关节角度作为IK种子，避免跳跃
2. **无解处理**: IK失败时保持当前位置，记录警告
3. **关节限位**: IK结果需要clip到关节限制范围内

### 姿态增量合成
使用轴角（axis-angle）表示的旋转合成：
```python
current_rot = R.from_rotvec(current_tcp_pose[3:6])
delta_rot = R.from_rotvec(delta_pose[3:6])
target_rot = delta_rot * current_rot  # 左乘：基座系增量
```

### 控制频率考虑
- **环境step频率**: 10 Hz（`step_frequency: 10.0`）
- **控制器频率**: 500 Hz（RTDE标准）
- 控制器内部以500Hz平滑插值到目标关节位置

### 安全性
- 工作空间限制：限制TCP位置范围
- 关节限位：确保关节角度在安全范围内
- IK失败保护：无解时保持当前位置不动

## 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| IK频繁失败 | 控制不连续 | 1. 调小 `pose_action_scale`<br>2. 添加工作空间限制<br>3. IK失败时保持位置 |
| 关节速度过快 | 机器人急停 | 1. 限制单步增量大小<br>2. 控制器内部有速度限制 |
| SpaceMouse不兼容 | 遥操作失效 | 在wrapper中根据模式选择逻辑 |
| 向后兼容性破坏 | 旧配置失效 | 通过 `action_mode` 保持双模式支持 |

## 预期效果

改造后：
- ✅ 动作空间统一为增量形式，与Franka一致
- ✅ 便于策略迁移和多机器人训练
- ✅ 保留原有关节控制模式作为备选
- ✅ SpaceMouse遥操作更加直观
- ✅ 底层控制器无需修改，稳定可靠

## 参考实现位置

- Franka增量控制: `rlinf/envs/realworld/franka/franka_env.py:301-340`
- UR5E IK参考: `rlinf/envs/realworld/common/wrappers/ur5e_spacemouse_intervention.py:95-147`
- 控制器IK接口: `rlinf/envs/realworld/ur5e/ur5e_controller.py:268-298`
