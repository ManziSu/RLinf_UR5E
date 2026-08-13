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

import importlib
import ipaddress
import warnings
from dataclasses import dataclass
from typing import Optional

from ..hardware import (
    Hardware,
    HardwareConfig,
    HardwareInfo,
    HardwareResource,
    NodeHardwareConfig,
)
from .auto_config import RobotAutoConfig


@dataclass
class UR5eHWInfo(HardwareInfo):
    """Hardware information for a UR5e robotic system."""

    config: "UR5eConfig"

    @property
    def robot_ip(self) -> Optional[str]:
        """Robot IP address."""
        return self.config.robot_ip

    @property
    def camera_serials(self) -> Optional[list[str]]:
        """Camera serial numbers."""
        return self.config.camera_serials

    @property
    def camera_type(self) -> str:
        """Camera backend type."""
        return self.config.camera_type

    @property
    def controller_node_rank(self) -> Optional[int]:
        """Node rank where UR5eController should run."""
        return self.config.controller_node_rank


@Hardware.register()
class UR5eRobot(Hardware):
    """Hardware policy for UR5e robotic systems.

    The UR5e uses Universal Robots' RTDE (Real-Time Data Exchange) protocol
    for communication. This hardware policy handles enumeration, validation,
    and camera setup for UR5e arms.
    """

    HW_TYPE = "UR5e"
    ROBOT_PING_COUNT: int = 2
    ROBOT_PING_TIMEOUT: int = 1  # in seconds

    @classmethod
    def enumerate(
        cls, node_rank: int, configs: Optional[list["UR5eConfig"]] = None
    ) -> Optional[HardwareResource]:
        """Enumerate the UR5e robot resources on a node.

        Args:
            node_rank: The rank of the node being enumerated.
            configs: The configurations for the hardware on a node.

        Returns:
            Optional[HardwareResource]: An object representing the hardware resources.
                None if no hardware is found.
        """
        assert configs is not None, (
            "UR5e robot hardware requires explicit configurations for robot IP "
            "and camera serials for its controller nodes."
        )
        robot_configs: list["UR5eConfig"] = []
        for config in configs:
            if isinstance(config, UR5eConfig) and config.node_rank == node_rank:
                robot_configs.append(config)

        # Fill unset fields from env vars (e.g. ``ROBOT_IP``), one value per
        # config when several robots share this node. With no configs given,
        # create one per comma-separated ``ROBOT_IP``. A remote arm's
        # ``robot_ip`` may stay unset here; the controller resolves it from its
        # own node at launch.
        robot_configs = RobotAutoConfig.resolve(
            robot_configs,
            config_cls=UR5eConfig,
            node_rank=node_rank,
            count_fields=("robot_ip",),
        )

        if robot_configs:
            ur5e_infos = []

            for config in robot_configs:
                camera_type = getattr(config, "camera_type", "realsense")
                cameras = cls.enumerate_cameras(camera_type)

                # Use auto-detected cameras when not explicitly specified
                if config.camera_serials is None:
                    config.camera_serials = list(cameras)

                ur5e_infos.append(
                    UR5eHWInfo(
                        type=cls.HW_TYPE,
                        model=cls.HW_TYPE,
                        config=config,
                    )
                )

                if config.disable_validate:
                    continue

                # Ping only when the IP is known here; a remote arm's IP is
                # resolved later on the controller's node.
                if config.robot_ip is not None:
                    try:
                        from icmplib import ping
                    except ImportError:
                        raise ImportError(
                            f"icmplib is required for UR5e robot IP connectivity check, "
                            f"but it is not installed on the node with rank {node_rank}."
                        )
                    try:
                        response = ping(
                            config.robot_ip,
                            count=cls.ROBOT_PING_COUNT,
                            timeout=cls.ROBOT_PING_TIMEOUT,
                        )
                        if not response.is_alive:
                            raise ConnectionError
                    except ConnectionError as e:
                        raise ConnectionError(
                            f"Cannot reach UR5e robot at IP {config.robot_ip} "
                            f"from node rank {node_rank}. Error: {e}"
                        )
                    except PermissionError as e:
                        warnings.warn(
                            f"Permission denied when trying to ping UR5e robot at IP {config.robot_ip} "
                            f"from node rank {node_rank}. This may be due to insufficient permissions "
                            f"to send ICMP packets. Ignoring the ping test. Error: {e}"
                        )
                    except Exception as e:
                        warnings.warn(
                            f"An unexpected error occurred while pinging UR5e robot at IP {config.robot_ip} "
                            f"from node rank {node_rank}. Ignoring the ping test. Error: {e}"
                        )

                # Validate camera SDK and serials
                cls._validate_camera_sdk(camera_type, node_rank)
                if not cameras:
                    warnings.warn(
                        f"No {camera_type} cameras are connected to node rank {node_rank}. "
                        f"UR5e robot environment will run without camera observations."
                    )
                if config.camera_serials:
                    for serial in config.camera_serials:
                        if serial not in cameras:
                            raise ValueError(
                                f"Camera with serial {serial} is not connected to node rank {node_rank}. "
                                f"Available {camera_type} cameras: {cameras}."
                            )

            return HardwareResource(type=cls.HW_TYPE, infos=ur5e_infos)
        return None

    @classmethod
    def enumerate_cameras(cls, camera_type: str = "realsense") -> set[str]:
        """Enumerate connected camera serial numbers.

        Args:
            camera_type: ``"realsense"``, ``"zed"``, ``"lumos"``, or ``"basler"``.
        """
        cameras: set[str] = set()
        ct = camera_type.lower()
        if ct == "zed":
            try:
                import pyzed.sl as sl
            except ImportError:
                return cameras
            for dev in sl.Camera.get_device_list():
                cameras.add(str(dev.serial_number))
        elif ct == "lumos":
            from rlinf.envs.realworld.common.camera.lumos_camera import LumosCamera

            cameras.update(LumosCamera.get_device_serial_numbers())
        elif ct == "basler":
            from rlinf.envs.realworld.common.camera.basler_camera import BaslerCamera

            cameras.update(BaslerCamera.get_device_serial_numbers())
        else:
            try:
                import pyrealsense2 as rs
            except ImportError:
                return cameras
            for device in rs.context().devices:
                cameras.add(device.get_info(rs.camera_info.serial_number))
        return cameras

    @staticmethod
    def _validate_camera_sdk(camera_type: str, node_rank: int) -> None:
        """Validate that the required camera SDK is installed."""
        ct = camera_type.lower()
        if ct == "zed":
            try:
                importlib.import_module("pyzed.sl")
            except ModuleNotFoundError:
                raise ModuleNotFoundError(
                    f"pyzed (ZED SDK) is required for ZED cameras, "
                    f"but it is not installed on node rank {node_rank}."
                )
        elif ct == "lumos":
            try:
                importlib.import_module("cv2")
            except ModuleNotFoundError:
                raise ModuleNotFoundError(
                    f"opencv-python (cv2) is required for Lumos V4L2 cameras, "
                    f"but it is not installed on node rank {node_rank}."
                )
        elif ct == "basler":
            try:
                importlib.import_module("pypylon")
            except ModuleNotFoundError:
                raise ModuleNotFoundError(
                    f"pypylon is required for Basler cameras, "
                    f"but it is not installed on node rank {node_rank}."
                )
        else:
            try:
                importlib.import_module("pyrealsense2")
            except ModuleNotFoundError:
                raise ModuleNotFoundError(
                    f"pyrealsense2 is required for RealSense cameras, "
                    f"but it is not installed on node rank {node_rank}."
                )


@NodeHardwareConfig.register_hardware_config(UR5eRobot.HW_TYPE)
@dataclass
class UR5eConfig(HardwareConfig):
    """Configuration for a UR5e robotic system.

    The UR5e is a collaborative robot arm from Universal Robots with 6 degrees
    of freedom. It communicates via the RTDE (Real-Time Data Exchange) protocol
    over TCP/IP at 500 Hz control frequency.
    """

    robot_ip: Optional[str] = None
    """IP address of the UR5e robot controller.
    When unset in YAML it is auto-detected from the ``ROBOT_IP`` environment
    variable on the node where the arm is enumerated. For a remote
    ``controller_node_rank`` it may stay unset here and be resolved by the
    controller from its node's hardware infos at launch."""

    camera_serials: Optional[list[str]] = None
    """List of camera serial numbers associated with the robot.
    When None, all detected cameras on the node will be used."""

    camera_type: str = "realsense"
    """Camera backend: ``"realsense"``, ``"zed"``, or ``"lumos"``."""

    gripper_type: str = "robotiq_2f85"
    """Gripper backend: ``"robotiq_2f85"``, ``"onrobot_rg2"``, or ``"parallel"``."""

    gripper_connection: Optional[str] = None
    """Serial port or connection string for the gripper (e.g. ``"/dev/ttyUSB0"``).
    Required for Robotiq and OnRobot grippers that use Modbus RTU or serial communication."""

    control_frequency: float = 500.0
    """RTDE control loop frequency in Hz. UR standard is 500 Hz."""

    controller_node_rank: Optional[int] = None
    """Node rank where :class:`UR5eController` should run.
    When ``None`` (default), the controller is co-located with the env
    worker. Set this when the arm and cameras are on different machines
    (e.g. cameras on a GPU server, arm on a control PC)."""

    disable_validate: bool = False
    """Whether to disable validation of robot IP connectivity and camera serials.
    Useful for dry-run configuration testing."""

    def __post_init__(self):
        """Post-initialization to validate the configuration."""
        assert isinstance(self.node_rank, int), (
            f"'node_rank' in UR5e config must be an integer. "
            f"But got {type(self.node_rank)}."
        )

        # ``robot_ip`` may be left unset here and resolved later from an
        # environment variable (during enumeration) or from the controller
        # node's hardware infos (at controller launch); only validate when
        # a value is present.
        if self.robot_ip is not None:
            try:
                ipaddress.ip_address(self.robot_ip)
            except ValueError:
                raise ValueError(
                    f"'robot_ip' in UR5e config must be a valid IP address. "
                    f"But got {self.robot_ip}."
                )

        if self.camera_serials:
            self.camera_serials = list(self.camera_serials)

        # Validate control frequency
        if self.control_frequency <= 0 or self.control_frequency > 1000:
            raise ValueError(
                f"'control_frequency' must be in range (0, 1000] Hz. "
                f"But got {self.control_frequency}. UR5e standard is 500 Hz."
            )
