# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wrapper-stack builders shared by realworld task factories."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import gymnasium as gym

from rlinf.envs.realworld.common.wrappers.dual_gello_joint_intervention import (
    DualGelloJointIntervention,
)
from rlinf.envs.realworld.common.wrappers.euler_obs import Quat2EulerWrapper
from rlinf.envs.realworld.common.wrappers.gello_intervention import (
    GelloIntervention,
)
from rlinf.envs.realworld.common.wrappers.gripper_close import GripperCloseEnv
from rlinf.envs.realworld.common.wrappers.keyboard_eval_control_wrapper import (
    KeyboardEvalControlWrapper,
)
from rlinf.envs.realworld.common.wrappers.keyboard_rlt_policy_switch_wrapper import (
    KeyboardRLTPolicySwitchWrapper,
)
from rlinf.envs.realworld.common.wrappers.keyboard_start_end_wrapper import (
    KeyboardStartEndWrapper,
)
from rlinf.envs.realworld.common.wrappers.keyboard_start_end_with_port_selection import (
    KeyboardStartEndWithPortSelection,
)
from rlinf.envs.realworld.common.wrappers.keyboard_tcp_intervention import (
    KeyboardTCPIntervention,
)
from rlinf.envs.realworld.common.wrappers.pico_intervention import (
    DualFrankaTcpPicoIntervention,
    PicoIntervention,
)
from rlinf.envs.realworld.common.wrappers.relative_frame import RelativeFrame
from rlinf.envs.realworld.common.wrappers.reward_done_wrapper import (
    KeyboardRewardDoneMultiStageWrapper,
    KeyboardRewardDoneWrapper,
)
from rlinf.envs.realworld.common.wrappers.keyboard_reward_with_port_selection import (
    KeyboardRewardWithPortSelection,
)
from rlinf.envs.realworld.common.wrappers.spacemouse_intervention import (
    SpacemouseIntervention,
)
from rlinf.envs.realworld.common.wrappers.ur5e_spacemouse_intervention import (
    UR5eSpacemouseIntervention,
)
from rlinf.envs.realworld.common.wrappers.spacemouse_with_keyboard_start_end import (
    SpacemouseWithKeyboardStartEnd,
)


def _load_dexhand_intervention():
    """Import DexHandIntervention only when dex-hand teleop is requested."""
    try:
        from rlinf.envs.realworld.common.wrappers.dexhand_intervention import (
            DexHandIntervention,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] == "rlinf_dexhand":
            raise ModuleNotFoundError(
                "DexHandIntervention requires optional dependency "
                "'rlinf_dexhand'. Install it before enabling "
                "dexterous-hand teleoperation."
            ) from exc
        raise
    return DexHandIntervention


def _validate_teleop_mode(**modes: bool) -> None:
    active_modes = [name for name, enabled in modes.items() if bool(enabled)]
    if len(active_modes) > 1:
        raise ValueError(
            "Only one teleop mode can be active at a time. "
            f"Active modes: {', '.join(active_modes)}."
        )


def _apply_keyboard_wrapper(
    env: gym.Env,
    mode: Optional[str],
    enable_port_selection: bool = False,
    require_port_before_action: bool = True,
) -> gym.Env:
    config = env.get_wrapper_attr("config")
    if config.is_dummy or not mode:
        return env
    if mode == "multi_stage":
        return KeyboardRewardDoneMultiStageWrapper(env)
    if mode == "single_stage":
        # Use port-selection-aware wrapper if enabled
        if enable_port_selection:
            return KeyboardRewardWithPortSelection(
                env,
                enable_port_selection=True,
                require_port_before_action=require_port_before_action,
            )
        return KeyboardRewardDoneWrapper(env)
    if mode == "start_end":
        if enable_port_selection:
            return KeyboardStartEndWithPortSelection(env, enable_port_selection=True)
        return KeyboardStartEndWrapper(env)
    if mode == "start_end_spacemouse":
        # UR5e-only: apply_ur5e_wrappers builds the combined SpaceMouse +
        # start/end wrapper itself and returns before reaching here. Any other
        # robot arriving with this mode would otherwise get no recording control
        # at all, and collection would hang waiting for a 'v' that never lands.
        raise ValueError(
            "keyboard_reward_wrapper='start_end_spacemouse' is only supported "
            "for the UR5e wrapper stack (apply_ur5e_wrappers). Use "
            "'start_end' plus the robot's own teleop wrapper instead."
        )
    if mode == "eval_control":
        return KeyboardEvalControlWrapper(env)
    if mode == "rlt_policy_switch":
        return KeyboardRLTPolicySwitchWrapper(
            env, enable_port_selection=enable_port_selection
        )
    return env


def apply_single_arm_wrappers(env: gym.Env, cfg: Mapping[str, Any]) -> gym.Env:
    """Wrapper stack for single-arm realworld envs (franka single, xsquare)."""
    end_effector_type = str(
        getattr(getattr(env, "config", None), "end_effector_type", "franka_gripper")
    )
    is_dex_hand = end_effector_type.endswith("hand")

    no_gripper = cfg.get("no_gripper", True)
    if no_gripper and not is_dex_hand:
        env = GripperCloseEnv(env)

    use_spacemouse = cfg.get("use_spacemouse", True)
    use_gello = cfg.get("use_gello", False)
    use_pico = cfg.get("use_pico", False)
    _validate_teleop_mode(
        use_spacemouse=use_spacemouse,
        use_gello=use_gello,
        use_pico=use_pico,
    )

    gripper_enabled = not no_gripper

    if not env.config.is_dummy and use_spacemouse:
        if is_dex_hand:
            glove_cfg = cfg.get("glove_config", {})
            DexHandIntervention = _load_dexhand_intervention()
            env = DexHandIntervention(
                env,
                left_port=glove_cfg.get("left_port", "/dev/ttyACM0"),
                right_port=glove_cfg.get("right_port", None),
                glove_frequency=glove_cfg.get("frequency", 60),
                glove_config_file=glove_cfg.get("config_file", None),
            )
        else:
            env = SpacemouseIntervention(env, gripper_enabled=gripper_enabled)

    if not env.config.is_dummy and use_gello:
        if is_dex_hand:
            raise ValueError("use_gello=True is not supported for ruiyan_hand.")
        gello_port = cfg.get("gello_port", None)
        if gello_port is None:
            raise ValueError(
                "use_gello=True requires 'gello_port' in the env config "
                "(e.g. env.eval.gello_port)."
            )
        env = GelloIntervention(env, port=gello_port, gripper_enabled=gripper_enabled)

    if not env.config.is_dummy and use_pico:
        if is_dex_hand:
            raise ValueError("use_pico=True is not supported for dexterous hands.")
        pico_cfg = dict(cfg.get("pico", {}))
        env = PicoIntervention(env, gripper_enabled=gripper_enabled, **pico_cfg)

    env = _apply_keyboard_wrapper(env, cfg.get("keyboard_reward_wrapper", None))

    if cfg.get("use_relative_frame", True):
        env = RelativeFrame(env)
    env = Quat2EulerWrapper(env)
    return env


def apply_dual_franka_joint_wrappers(env: gym.Env, cfg: Mapping[str, Any]) -> gym.Env:
    config = env.get_wrapper_attr("config")
    if cfg.get("no_gripper", True):
        # No DualGripperCloseEnv yet, so a 12D action would blow up as reshape(2,7).
        raise NotImplementedError(
            "no_gripper=True not supported for dual-arm envs (no DualGripperCloseEnv)."
        )

    use_pico = cfg.get("use_pico", False)
    use_gello_joint = cfg.get("use_gello_joint", False)
    if cfg.get("use_spacemouse", False) or cfg.get("use_gello", False):
        raise ValueError(
            "Dual-arm Franka envs do not support use_spacemouse=True or "
            "use_gello=True. Use use_gello_joint=True for GELLO-joint teleop "
            "or use_pico=True for dual-arm PICO teleop."
        )
    _validate_teleop_mode(use_gello_joint=use_gello_joint, use_pico=use_pico)

    if not config.is_dummy and use_gello_joint:
        left_port = cfg.get("left_gello_port", None)
        right_port = cfg.get("right_gello_port", None)
        if left_port is None or right_port is None:
            raise ValueError(
                "use_gello_joint=True requires both "
                "'left_gello_port' and 'right_gello_port' in the env config."
            )
        env = DualGelloJointIntervention(
            env,
            left_port=left_port,
            right_port=right_port,
            gripper_enabled=True,
            use_delta=getattr(config, "joint_action_mode", None) == "delta",
            action_scale=getattr(config, "joint_action_scale", 0.1),
            direct_stream=getattr(config, "teleop_direct_stream", False),
            stream_period=cfg.get("gello_joint_stream_period", 0.001),
        )

    if not config.is_dummy and use_pico:
        if getattr(env.unwrapped, "PER_ARM_ACTION_DIM", None) != 10:
            raise ValueError(
                "use_pico=True for dual-arm Franka is implemented for "
                "DualFrankaTcpEnv-v1 only. Use env/realworld_dual_franka_tcp_rot6d."
            )
        pico_cfg = dict(cfg.get("pico", {}))
        env = DualFrankaTcpPicoIntervention(
            env,
            gripper_enabled=True,
            **pico_cfg,
        )

    env = _apply_keyboard_wrapper(env, cfg.get("keyboard_reward_wrapper", None))
    return env


def apply_ur5e_wrappers(env: gym.Env, cfg: Mapping[str, Any]) -> gym.Env:
    """Wrapper stack for the UR5e env.

    UR5e takes 7-D end-effector pose increments and returns a joint/TCP-state +
    camera-frame observation. The Cartesian-pose wrappers used by the Franka
    single-arm stack (``RelativeFrame`` / ``Quat2EulerWrapper``) are still
    intentionally NOT applied: they expect a quaternion TCP pose in the
    observation, whereas UR5e reports axis-angle, and ``RelativeFrame`` would
    re-express actions in a frame the env does not use. ``GripperCloseEnv`` is
    likewise skipped so the full 7-D action reaches the robot.

    The stack applies only:
      * the SpaceMouse or keyboard teleop intervention wrapper, which supplies the
        ``intervene_action`` / ``intervene_flag`` infos used for BC targets
        (GELLO is not supported here -- see below); and
      * the keyboard wrapper selected by ``keyboard_reward_wrapper``:
        ``rlt_policy_switch`` for RLT Stage-2 (produces ``rlt_switch_flags`` to
        hand control from the frozen VLA to the Stage-2 actor), or ``start_end``
        for teleop data collection (produces ``keyboard_event`` / ``keyboard_phase``
        recording boundaries consumed by ``collect_real_data.py``).
    """
    config = env.get_wrapper_attr("config")

    use_spacemouse = cfg.get("use_spacemouse", False)
    use_keyboard = cfg.get("use_keyboard", False)
    use_gello = cfg.get("use_gello", False)
    keyboard_reward_wrapper = cfg.get("keyboard_reward_wrapper", None)

    # Special case: SpaceMouse + keyboard start/end combo mode
    if keyboard_reward_wrapper == "start_end_spacemouse":
        if not use_spacemouse:
            raise ValueError(
                "keyboard_reward_wrapper='start_end_spacemouse' requires "
                "use_spacemouse=True. Set use_spacemouse: true in your config."
            )
        if use_keyboard:
            raise ValueError(
                "keyboard_reward_wrapper='start_end_spacemouse' conflicts with "
                "use_keyboard=True. Set use_keyboard: false (SpaceMouse handles motion)."
            )
        # Apply the combined wrapper that handles both SpaceMouse control and
        # keyboard start/end/port selection
        if not config.is_dummy:
            sm_cfg = dict(cfg.get("spacemouse", {}))
            enable_port_selection = cfg.get("enable_port_selection", False)
            env = SpacemouseWithKeyboardStartEnd(
                env,
                gripper_enabled=True,
                enable_port_selection=enable_port_selection,
                **sm_cfg
            )
        return env

    # Standard teleop modes (original behavior)
    _validate_teleop_mode(
        use_spacemouse=use_spacemouse,
        use_keyboard=use_keyboard,
        use_gello=use_gello,
    )

    if not config.is_dummy and use_spacemouse:
        # UR5e-specific wrapper rather than the base SpacemouseIntervention: it
        # scales the deflection into the env's normalized EE-delta units (and
        # still does IK itself under action_mode="joint").
        sm_cfg = dict(cfg.get("spacemouse", {}))
        env = UR5eSpacemouseIntervention(env, gripper_enabled=True, **sm_cfg)

    if not config.is_dummy and use_keyboard:
        # Keyboard teleoperation: WASDQE for position, IJKLUO for orientation
        kb_cfg = dict(cfg.get("keyboard", {}))
        env = KeyboardTCPIntervention(env, **kb_cfg)

    if not config.is_dummy and use_gello:
        # GelloIntervention reads a 7-D quaternion TCP pose and a 3-entry
        # [pos, ori, gripper] action scale (Franka conventions). UR5e reports a
        # 6-D axis-angle pose and a 6-entry per-axis scale, so the wrapper would
        # mis-drive the arm rather than fail. Refuse instead of guessing.
        raise NotImplementedError(
            "use_gello=True is not supported for UR5e: GelloIntervention "
            "assumes a quaternion TCP pose and Franka-style action_scale. "
            "Use use_spacemouse=True or use_keyboard=True for UR5e teleop."
        )

    env = _apply_keyboard_wrapper(
        env,
        keyboard_reward_wrapper,
        enable_port_selection=cfg.get("enable_port_selection", False),
        require_port_before_action=cfg.get("require_port_before_action", True),
    )
    return env
