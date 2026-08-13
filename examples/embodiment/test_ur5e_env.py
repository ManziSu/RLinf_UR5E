#!/usr/bin/env python3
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

"""Test script for UR5e environment hardware check."""

import argparse
import time

import numpy as np

from rlinf.envs.realworld.ur5e import UR5eEnv, UR5eRobotConfig


def main():
    parser = argparse.ArgumentParser(description="Test UR5e environment")
    parser.add_argument(
        "--robot_ip",
        type=str,
        default="192.168.1.10",
        help="UR5e robot IP address",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Run in dummy mode (no hardware)",
    )
    parser.add_argument(
        "--action_mode",
        type=str,
        default="delta_pose",
        choices=["delta_pose", "joint"],
        help="Action semantics: normalized EE pose increments (default) or "
        "absolute joint positions",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("UR5e Environment Hardware Check")
    print("=" * 60)

    # Create config
    config = UR5eRobotConfig(
        robot_ip=args.robot_ip,
        camera_serials=[],  # No cameras for basic test
        control_frequency=500.0,
        enable_gripper=True,
        gripper_type="robotiq_2f85",
        enable_camera_player=False,
        is_dummy=args.dummy,
        use_dense_reward=True,
        step_frequency=10.0,
        action_mode=args.action_mode,
    )

    print(f"\nConfiguration:")
    print(f"  Robot IP: {config.robot_ip}")
    print(f"  Control Frequency: {config.control_frequency} Hz")
    print(f"  Gripper: {config.gripper_type}")
    print(f"  Dummy Mode: {config.is_dummy}")
    print(f"  Action Mode: {config.action_mode}")
    if config.action_mode == "delta_pose":
        print(f"  Pose Action Scale: {config.pose_action_scale}")

    if config.action_mode != "delta_pose":
        print(
            "\nNOTE: --action_mode joint sends ABSOLUTE joint positions. "
            "This script's motion test only covers delta_pose."
        )

    # Create environment
    print("\nInitializing environment...")
    env = UR5eEnv(config=config, worker_info=None, hardware_info=None, env_idx=0)

    if args.dummy:
        print("\n✓ Environment created in dummy mode")
        print("  (No hardware connection needed)")
    else:
        print("\n✓ Environment created and connected to robot")

    # Reset environment
    print("\nResetting environment...")
    obs, info = env.reset()
    print("✓ Reset successful")

    # Print observation structure
    print("\nObservation structure:")
    print(f"  State keys: {list(obs['state'].keys())}")
    print(f"  Joint positions: {obs['state']['joint_positions']}")
    print(f"  TCP pose: {obs['state']['tcp_pose']}")

    if not args.dummy:
        # Test motion. Actions are normalized TCP increments
        # [dx, dy, dz, drx, dry, drz, gripper]; zeros hold the current pose.
        print("\nTesting end-effector delta motion...")
        print("  Stepping +x then -x to return near the start...")

        initial_tcp = obs["state"]["tcp_pose"].copy()
        hold = np.zeros(7, dtype=np.float32)

        for i in range(5):
            action = hold.copy()
            action[0] = 0.5  # half-scale step along +x
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"  +x step {i + 1}: tcp={obs['state']['tcp_pose'][:3]}, "
                f"reward={reward:.4f}, ik_failures={info.get('ik_failures', 0)}"
            )

        for i in range(5):
            action = hold.copy()
            action[0] = -0.5  # retrace along -x
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"  -x step {i + 1}: tcp={obs['state']['tcp_pose'][:3]}, "
                f"reward={reward:.4f}, ik_failures={info.get('ik_failures', 0)}"
            )

        drift = np.linalg.norm(obs["state"]["tcp_pose"][:3] - initial_tcp[:3])
        print(f"✓ Motion test complete (net position drift: {drift:.4f} m)")

        # Test gripper. A zero pose delta keeps the arm still.
        print("\nTesting gripper...")
        print("  Opening gripper...")
        action = hold.copy()
        action[6] = 1.0
        obs, reward, terminated, truncated, info = env.step(action)

        print("  Closing gripper...")
        action = hold.copy()
        action[6] = 0.0
        obs, reward, terminated, truncated, info = env.step(action)

        print("✓ Gripper test complete")

        print("\nHolding pose (zero action)...")
        obs, reward, terminated, truncated, info = env.step(hold.copy())
        print(f"✓ Hold verified, tcp={obs['state']['tcp_pose'][:3]}")

    # Cleanup
    print("\nCleaning up...")
    env.close()
    print("✓ Environment closed")

    print("\n" + "=" * 60)
    print("Hardware check completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
