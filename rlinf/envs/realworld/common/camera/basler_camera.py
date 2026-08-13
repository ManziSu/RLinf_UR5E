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

"""Basler camera capture using pypylon SDK.

Basler cameras are industrial-grade cameras widely used in robotics and
machine vision applications. This implementation supports both USB and GigE
camera models through the pypylon Python bindings.

Requirements:
    - pypylon: ``pip install pypylon``
"""

from typing import Optional

import numpy as np

from rlinf.utils.logging import get_logger

from .base_camera import BaseCamera, CameraInfo

_logger = get_logger()


class BaslerCamera(BaseCamera):
    """Camera capture for Basler industrial cameras.

    Supports Basler USB3 and GigE Vision cameras through the pypylon SDK.
    The interface is identical to :class:`RealSenseCamera`: ``open``,
    ``close``, ``get_frame`` return BGR ``uint8`` numpy arrays.

    Basler cameras typically output in Bayer or RGB format; this class
    converts to BGR for consistency with other camera implementations.

    Example:
        >>> camera_info = CameraInfo(
        ...     name="basler_wrist",
        ...     serial_number="12345678",
        ...     camera_type="basler",
        ...     resolution=(1920, 1080),
        ...     fps=30
        ... )
        >>> camera = BaslerCamera(camera_info)
        >>> camera.open()
        >>> frame = camera.get_frame()  # Returns BGR numpy array
        >>> camera.close()
    """

    def __init__(self, camera_info: CameraInfo):
        try:
            from pypylon import pylon
        except ImportError:
            raise ImportError(
                "pypylon is required for Basler camera support. "
                "Install with: pip install pypylon"
            )

        super().__init__(camera_info)
        self._pylon = pylon

        # Create an instant camera object with the specified serial number
        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()

        target_device = None
        for device in devices:
            if device.GetSerialNumber() == camera_info.serial_number:
                target_device = device
                break

        if target_device is None:
            available_serials = [d.GetSerialNumber() for d in devices]
            raise RuntimeError(
                f"Basler camera with serial number '{camera_info.serial_number}' not found. "
                f"Available cameras: {available_serials}"
            )

        self._camera = pylon.InstantCamera(tl_factory.CreateDevice(target_device))
        self._camera.Open()

        # Configure camera parameters
        self._configure_camera(camera_info)

        # Create a converter to convert grabbed images to BGR format
        self._converter = pylon.ImageFormatConverter()
        self._converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        self._converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

        # Start grabbing
        self._camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

        _logger.info(
            "Basler camera opened: %s (serial: %s, model: %s)",
            camera_info.name,
            camera_info.serial_number,
            target_device.GetModelName(),
        )

    def _configure_camera(self, camera_info: CameraInfo):
        """Configure camera parameters based on CameraInfo."""
        try:
            # Set resolution
            self._camera.Width.SetValue(camera_info.resolution[0])
            self._camera.Height.SetValue(camera_info.resolution[1])

            # Set frame rate (if supported by the camera model)
            if self._camera.AcquisitionFrameRateEnable.IsWritable():
                self._camera.AcquisitionFrameRateEnable.SetValue(True)
                if self._camera.AcquisitionFrameRate.IsWritable():
                    # Clamp to camera's supported range
                    min_fps = self._camera.AcquisitionFrameRate.GetMin()
                    max_fps = self._camera.AcquisitionFrameRate.GetMax()
                    fps = max(min_fps, min(camera_info.fps, max_fps))
                    self._camera.AcquisitionFrameRate.SetValue(fps)
                    if fps != camera_info.fps:
                        _logger.warning(
                            "Requested FPS %d clamped to %.2f (camera range: %.2f - %.2f)",
                            camera_info.fps,
                            fps,
                            min_fps,
                            max_fps,
                        )

            # Set pixel format to a common format for easier conversion
            # Many Basler cameras support BayerRG8, RGB8, or Mono8
            if self._camera.PixelFormat.IsWritable():
                available_formats = self._camera.PixelFormat.Symbolics
                # Prefer RGB8 or BayerRG8 for color, Mono8 for grayscale
                preferred_formats = ["RGB8", "BayerRG8", "BayerBG8", "BayerGR8", "BayerGB8"]
                for fmt in preferred_formats:
                    if fmt in available_formats:
                        self._camera.PixelFormat.SetValue(fmt)
                        _logger.info("Set pixel format to: %s", fmt)
                        break

            # Set exposure mode to continuous (auto exposure)
            if self._camera.ExposureAuto.IsWritable():
                self._camera.ExposureAuto.SetValue("Continuous")

            # Set gain mode to auto
            if self._camera.GainAuto.IsWritable():
                self._camera.GainAuto.SetValue("Continuous")

            # Set white balance to auto (if supported)
            if hasattr(self._camera, "BalanceWhiteAuto") and self._camera.BalanceWhiteAuto.IsWritable():
                self._camera.BalanceWhiteAuto.SetValue("Continuous")

        except Exception as e:
            _logger.warning(
                "Some camera parameters could not be configured: %s. "
                "Using camera defaults.",
                e,
            )

    def _read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the Basler camera.

        Returns:
            (success, frame) where frame is a BGR uint8 numpy array,
            or (False, None) on failure.
        """
        try:
            # Wait for an image and retrieve it
            grab_result = self._camera.RetrieveResult(
                5000, self._pylon.TimeoutHandling_ThrowException
            )

            if grab_result.GrabSucceeded():
                # Convert the grabbed image to BGR format
                image = self._converter.Convert(grab_result)
                frame = image.GetArray()

                # Apply crop if specified
                if self._camera_info.crop_region is not None:
                    frame = self._apply_crop(frame)

                grab_result.Release()
                return True, frame
            else:
                _logger.error(
                    "Basler camera grab failed: %s (error code: %d)",
                    grab_result.ErrorDescription,
                    grab_result.ErrorCode,
                )
                grab_result.Release()
                return False, None

        except Exception as e:
            _logger.error("Exception during Basler frame capture: %s", e)
            return False, None

    def _apply_crop(self, frame: np.ndarray) -> np.ndarray:
        """Apply crop region to the frame.

        Args:
            frame: Input frame (H, W, C).

        Returns:
            Cropped frame.
        """
        x1, y1, x2, y2 = self._camera_info.crop_region
        h, w = frame.shape[:2]

        # Convert normalized coordinates to pixel coordinates
        x1_px = int(x1 * w)
        y1_px = int(y1 * h)
        x2_px = int(x2 * w)
        y2_px = int(y2 * h)

        return frame[y1_px:y2_px, x1_px:x2_px]

    def _close_device(self) -> None:
        """Release Basler camera resources."""
        if hasattr(self, "_camera") and self._camera is not None:
            try:
                if self._camera.IsGrabbing():
                    self._camera.StopGrabbing()
                self._camera.Close()
                _logger.info("Basler camera closed: %s", self._camera_info.name)
            except Exception as e:
                _logger.error("Error closing Basler camera: %s", e)

    @staticmethod
    def get_device_serial_numbers() -> list[str]:
        """Return serial numbers of all connected Basler cameras.

        Returns:
            List of serial numbers as strings.

        Example:
            >>> serials = BaslerCamera.get_device_serial_numbers()
            >>> print(serials)
            ['12345678', '87654321']
        """
        try:
            from pypylon import pylon
        except ImportError:
            return []

        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        return [device.GetSerialNumber() for device in devices]

    @staticmethod
    def get_device_info() -> list[dict]:
        """Return detailed information about all connected Basler cameras.

        Returns:
            List of dictionaries containing camera information.

        Example:
            >>> info = BaslerCamera.get_device_info()
            >>> for cam in info:
            ...     print(f"{cam['model']} (S/N: {cam['serial']})")
        """
        try:
            from pypylon import pylon
        except ImportError:
            return []

        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()

        device_info_list = []
        for device in devices:
            info = {
                "serial": device.GetSerialNumber(),
                "model": device.GetModelName(),
                "vendor": device.GetVendorName(),
                "device_class": device.GetDeviceClass(),
                "friendly_name": device.GetFriendlyName(),
            }
            device_info_list.append(info)

        return device_info_list
