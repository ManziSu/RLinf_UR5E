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

"""Test script to verify SpaceMouse device is working correctly.

This script continuously reads SpaceMouse input and displays:
- 6-DOF motion values (x, y, z, roll, pitch, yaw)
- Button states (left, right)
- Action magnitude

Press Ctrl+C to exit.
"""

import time
import numpy as np
from rlinf.envs.realworld.common.spacemouse.spacemouse_expert import SpaceMouseExpert


def test_spacemouse():
    """Test the SpaceMouse connection and read values."""
    print("=" * 70)
    print("SpaceMouse Test")
    print("=" * 70)
    print("\nInitializing SpaceMouse...")

    try:
        spacemouse = SpaceMouseExpert()
        print("✅ SpaceMouse initialized successfully!")
        print("\nMove the SpaceMouse and press buttons to see values.")
        print("Press Ctrl+C to exit.\n")

        with np.printoptions(precision=3, suppress=True, linewidth=120):
            while True:
                action, buttons = spacemouse.get_action()
                magnitude = np.linalg.norm(action)

                # Format output
                print(f"\r6-DOF: {action}  |  Buttons: L={buttons[0]} R={buttons[1]}  |  Mag: {magnitude:.3f}  ", end="", flush=True)

                time.sleep(0.05)  # 20Hz update rate

    except KeyboardInterrupt:
        print("\n\n✅ Test completed.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("pyspacemouse talks to /dev/hidraw*, NOT /dev/input/js0, so a")
        print("readable js0 and membership in the 'input' group prove nothing here.")
        print("1. Confirm the USB id:  lsusb | grep -i 3dconnexion")
        print("2. Check hidraw perms:  ls -la /dev/hidraw*")
        print("   Default is 'crw------- root root' -> hidapi cannot open it.")
        print("3. Grant access via udev (vendor 256f = 3Dconnexion):")
        print("   echo 'KERNEL==\"hidraw*\", ATTRS{idVendor}==\"256f\", MODE=\"0666\", GROUP=\"plugdev\"' \\")
        print("     | sudo tee /etc/udev/rules.d/99-spacemouse.rules")
        print("   sudo udevadm control --reload-rules && sudo udevadm trigger")
        print("   The device's /dev/hidrawN should become 'crw-rw-rw- root plugdev'.")
        return 1

    return 0


if __name__ == "__main__":
    exit(test_spacemouse())
