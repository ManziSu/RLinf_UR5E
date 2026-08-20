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

"""Robotiq gripper control via UR controller URCap socket (port 63352).

This gripper driver connects to the Robotiq gripper through the UR controller's
URCap socket interface, allowing control without a direct USB-RS485 connection.
Compatible with the BaseGripper interface used by RLinf environments.
"""

import socket
import threading
import time
from typing import OrderedDict, Union

from rlinf.utils.logging import get_logger

from .base_gripper import BaseGripper


class RobotiqGripperSocket(BaseGripper):
    """Robotiq gripper control via UR controller socket (URCap).

    Connects to the gripper through the UR controller's Robotiq URCap
    socket interface on port 63352.
    """

    # WRITE VARIABLES
    ACT = "ACT"  # activate (1 while activated)
    GTO = "GTO"  # go to (perform motion with pos, for, spe)
    FOR = "FOR"  # force (0-255)
    SPE = "SPE"  # speed (0-255)
    POS = "POS"  # position (0-255), 0 = open, 255 = closed

    # READ VARIABLES
    STA = "STA"  # status (0=reset, 1=activating, 3=active)
    OBJ = "OBJ"  # object detection (0=moving, 1=outer grip, 2=inner grip, 3=at dest)

    ENCODING = "UTF-8"

    def __init__(self, robot_ip: str, port: int = 63352, max_width: float = 0.085):
        """Initialize the gripper connection.

        Args:
            robot_ip: IP address of the UR controller.
            port: URCap socket port (default 63352 for Robotiq).
            max_width: Maximum gripper opening in meters (0.085 for 2F-85).
        """
        self._logger = get_logger()
        self._robot_ip = robot_ip
        self._port = port
        self._max_width = max_width
        self.socket = None
        self.command_lock = threading.Lock()

        # Position range (calibrated during activation)
        self._min_position = 0
        self._max_position = 255

        # Connect and activate
        self._connect()
        self._activate()

    def _connect(self) -> None:
        """Connect to the gripper via UR controller socket."""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self._robot_ip, self._port))
            self.socket.settimeout(2.0)
            self._logger.info(f"Connected to Robotiq gripper via {self._robot_ip}:{self._port}")
        except Exception as e:
            self._logger.error(f"Failed to connect to gripper socket: {e}")
            raise

    def _set_var(self, variable: str, value: Union[int, float]) -> bool:
        """Set a gripper variable via socket command."""
        if self.socket is None:
            return False

        cmd = f"SET {variable} {int(value)}\n"
        try:
            with self.command_lock:
                self.socket.sendall(cmd.encode(self.ENCODING))
                data = self.socket.recv(1024)
            return data == b"ack"
        except Exception as e:
            self._logger.warning(f"Failed to set {variable}={value}: {e}")
            return False

    def _get_var(self, variable: str) -> int:
        """Get a gripper variable via socket command."""
        if self.socket is None:
            return 0

        cmd = f"GET {variable}\n"
        try:
            with self.command_lock:
                self.socket.sendall(cmd.encode(self.ENCODING))
                data = self.socket.recv(1024)

            var_name, value_str = data.decode(self.ENCODING).split()
            if var_name != variable:
                raise ValueError(f"Unexpected response: {data.decode(self.ENCODING)}")
            return int(value_str)
        except Exception as e:
            self._logger.warning(f"Failed to get {variable}: {e}")
            return 0

    def _activate(self) -> None:
        """Activate the gripper (required after connection)."""
        if not self._is_active():
            self._logger.info("Activating gripper...")
            # Reset first
            self._set_var(self.ACT, 0)
            time.sleep(0.5)

            # Activate
            self._set_var(self.ACT, 1)
            time.sleep(1.0)

            # Wait for activation to complete
            for _ in range(50):  # 5 second timeout
                if self._get_var(self.STA) == 3:  # Status = ACTIVE
                    self._logger.info("Gripper activated successfully")
                    # Auto-calibrate position range
                    self._auto_calibrate()
                    return
                time.sleep(0.1)

            self._logger.warning("Gripper activation timed out")

    def _is_active(self) -> bool:
        """Check if gripper is active."""
        return self._get_var(self.STA) == 3

    def _auto_calibrate(self) -> None:
        """Auto-calibrate gripper position range."""
        # Fully open
        self._move_raw(0, 128, 100)
        time.sleep(1.0)
        open_pos = self._get_var(self.POS)

        # Fully close
        self._move_raw(255, 128, 100)
        time.sleep(1.0)
        close_pos = self._get_var(self.POS)

        self._min_position = min(open_pos, close_pos)
        self._max_position = max(open_pos, close_pos)

        # Return to open position
        self._move_raw(self._min_position, 128, 100)
        time.sleep(0.5)

        self._logger.info(
            f"Gripper calibrated: [{self._min_position}, {self._max_position}]"
        )

    def _move_raw(self, position: int, speed: int, force: int) -> bool:
        """Send raw move command to gripper."""
        position = max(self._min_position, min(position, self._max_position))
        speed = max(0, min(speed, 255))
        force = max(0, min(force, 255))

        # Set position, speed, force
        self._set_var(self.POS, position)
        self._set_var(self.SPE, speed)
        self._set_var(self.FOR, force)

        # Execute move
        return self._set_var(self.GTO, 1)

    # BaseGripper interface implementation

    def move(self, position: float, speed: float = 0.5) -> None:
        """Move gripper to an absolute position.

        Args:
            position: Target position in meters (0 = closed, max_width = open).
            speed: Movement speed [0, 1].
        """
        # Convert meters to raw position (0-255, inverted: 0=open, 255=closed)
        normalized = position / self._max_width
        pos_raw = int((1.0 - normalized) * (self._max_position - self._min_position) + self._min_position)
        speed_raw = int(speed * 255)
        force_raw = 128  # Default medium force
        self._move_raw(pos_raw, speed_raw, force_raw)

    def is_ready(self) -> bool:
        """Whether the gripper is activated and ready to accept commands."""
        return self._is_active()

    def open(self, speed: float = 0.5, force: float = 0.5) -> None:
        """Open the gripper.

        Args:
            speed: Opening speed [0, 1].
            force: Opening force [0, 1].
        """
        speed_raw = int(speed * 255)
        force_raw = int(force * 255)
        self._move_raw(self._min_position, speed_raw, force_raw)

    def close(self, speed: float = 0.5, force: float = 0.5) -> None:
        """Close the gripper.

        Args:
            speed: Closing speed [0, 1].
            force: Closing force [0, 1].
        """
        speed_raw = int(speed * 255)
        force_raw = int(force * 255)
        self._move_raw(self._max_position, speed_raw, force_raw)

    @property
    def position(self) -> float:
        """Get current gripper position in meters (0 = closed, max_width = open)."""
        pos_raw = self._get_var(self.POS)
        # Convert from raw [min, max] to meters [0, max_width]
        # Note: raw position 0=open, 255=closed, so we invert
        normalized = 1.0 - (pos_raw - self._min_position) / max(
            1, self._max_position - self._min_position
        )
        return normalized * self._max_width

    @property
    def is_open(self) -> bool:
        """Check if gripper is fully open."""
        pos_raw = self._get_var(self.POS)
        return abs(pos_raw - self._min_position) < 10  # 10 units tolerance

    @property
    def is_closed(self) -> bool:
        """Check if gripper is fully closed."""
        pos_raw = self._get_var(self.POS)
        return abs(pos_raw - self._max_position) < 10

    def disconnect(self) -> None:
        """Close the socket connection."""
        if self.socket is not None:
            try:
                self.socket.close()
                self._logger.info("Gripper socket disconnected")
            except Exception as e:
                self._logger.warning(f"Error disconnecting gripper: {e}")
            finally:
                self.socket = None
