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

    ``resolution`` is the size of the returned frame, not a sensor window: the
    AOI is opened to the whole sensor and frames are scaled down in software
    (with hardware binning where the model supports it), so lowering the
    resolution costs detail rather than field of view.

    Example:
        >>> camera_info = CameraInfo(
        ...     name="basler_wrist",
        ...     serial_number="12345678",
        ...     camera_type="basler",
        ...     resolution=(1920, 1080),
        ...     fps=30,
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

        import cv2

        super().__init__(camera_info)
        self._pylon = pylon
        self._cv2 = cv2
        self._out_size = (
            int(camera_info.resolution[0]),
            int(camera_info.resolution[1]),
        )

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
            # Open the AOI to the full sensor and downscale in software instead.
            # ``Width``/``Height`` crop the sensor rather than scaling it, so
            # setting them to the requested resolution narrows the field of view
            # (a 640x480 window on a 1920x1200 sensor sees a third of the scene).
            #
            # Order matters, because binning shrinks the reported Width/Height
            # range: reset it, measure the true sensor size, pick the factor,
            # then re-open the AOI to the full (now binned) frame.
            self._reset_binning()
            self._maximize_aoi()
            # Binning, where available, does part of the downscale on the sensor:
            # less bandwidth and a cleaner image than resizing alone.
            self._apply_binning(camera_info.resolution)
            self._maximize_aoi()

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
                preferred_formats = [
                    "RGB8",
                    "BayerRG8",
                    "BayerBG8",
                    "BayerGR8",
                    "BayerGB8",
                ]
                for fmt in preferred_formats:
                    if fmt in available_formats:
                        self._camera.PixelFormat.SetValue(fmt)
                        _logger.info("Set pixel format to: %s", fmt)
                        break

            # Exposure: a fixed time when configured, otherwise auto exposure
            # bounded so it cannot outgrow the frame period.
            if camera_info.exposure_time_us is not None:
                self._set_fixed_exposure(camera_info.exposure_time_us)
            elif self._camera.ExposureAuto.IsWritable():
                self._camera.ExposureAuto.SetValue("Continuous")
                # Auto exposure on a dark scene will happily pick an exposure
                # longer than the frame period, which caps the achievable frame
                # rate below the requested one (exposure time is a hard limit on
                # frame rate) and starves the control loop. Bound it so the
                # camera keeps up, trading brightness for cadence.
                self._limit_auto_exposure(camera_info.fps)

            # Set gain mode to auto
            if self._camera.GainAuto.IsWritable():
                self._camera.GainAuto.SetValue("Continuous")

            # Set white balance to auto (if supported)
            if (
                hasattr(self._camera, "BalanceWhiteAuto")
                and self._camera.BalanceWhiteAuto.IsWritable()
            ):
                self._camera.BalanceWhiteAuto.SetValue("Continuous")

        except Exception as e:
            _logger.warning(
                "Some camera parameters could not be configured: %s. "
                "Using camera defaults.",
                e,
            )

    def _read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the Basler camera.

        Implements immediate retry for transient NULL pointer exceptions,
        which typically resolve on the next grab attempt.

        Returns:
            (success, frame) where frame is a BGR uint8 numpy array,
            or (False, None) on failure.
        """
        max_retries = 2  # Immediate retry for NULL pointer errors

        for attempt in range(max_retries):
            try:
                # Wait for an image and retrieve it
                grab_result = self._camera.RetrieveResult(
                    5000, self._pylon.TimeoutHandling_ThrowException
                )

                if grab_result.GrabSucceeded():
                    # Convert the grabbed image to BGR format
                    image = self._converter.Convert(grab_result)
                    frame = image.GetArray()

                    # Crop first: ``crop_region`` is expressed as fractions of the
                    # frame, so cropping the scaled image would keep the same region
                    # but leave the output smaller than the requested resolution.
                    if self._camera_info.crop_region is not None:
                        frame = self._apply_crop(frame)
                    frame = self._apply_resize(frame)

                    grab_result.Release()

                    # Log successful retry if this wasn't the first attempt
                    if attempt > 0:
                        _logger.info(
                            "[%s] Frame capture succeeded on retry %d",
                            self._camera_info.name,
                            attempt + 1,
                        )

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
                error_msg = str(e)
                # Only retry for NULL pointer errors, which are transient
                is_null_pointer_error = "NULL pointer" in error_msg or "No grab result data" in error_msg

                if is_null_pointer_error and attempt < max_retries - 1:
                    _logger.debug(
                        "[%s] Transient NULL pointer error (attempt %d/%d), retrying immediately...",
                        self._camera_info.name,
                        attempt + 1,
                        max_retries,
                    )
                    # No sleep needed - immediate retry usually works
                    continue
                else:
                    _logger.error("Exception during Basler frame capture: %s", e)
                    return False, None

        return False, None

    def _set_fixed_exposure(self, exposure_us: float) -> None:
        """Disable auto exposure and pin the exposure time to *exposure_us*.

        Node naming differs across Basler firmware generations: newer models use
        ``ExposureTime``, older ones ``ExposureTimeAbs``. The requested value is
        clamped to whatever the camera reports as its valid range.
        """
        try:
            if self._camera.ExposureAuto.IsWritable():
                self._camera.ExposureAuto.SetValue("Off")
        except Exception:  # noqa: BLE001 - some models lack the node entirely
            pass

        for node_name in ("ExposureTime", "ExposureTimeAbs"):
            try:
                node = self._camera.__getattr__(node_name)
                if not node.IsWritable():
                    continue
                capped = max(node.GetMin(), min(exposure_us, node.GetMax()))
                node.SetValue(capped)
            except Exception:  # noqa: BLE001 - node absent on this model
                continue
            if capped != exposure_us:
                _logger.warning(
                    "[%s] exposure %.0f us clamped to %.0f us (camera range: "
                    "%.0f - %.0f)",
                    self._camera_info.name,
                    exposure_us,
                    capped,
                    node.GetMin(),
                    node.GetMax(),
                )
            else:
                _logger.info(
                    "[%s] fixed exposure set to %.0f us (auto exposure off)",
                    self._camera_info.name,
                    capped,
                )
            return

        _logger.warning(
            "[%s] no writable exposure-time node found; exposure unchanged.",
            self._camera_info.name,
        )

    def _limit_auto_exposure(self, target_fps: int) -> None:
        """Cap the auto-exposure upper bound so the camera can sustain *target_fps*.

        Model coverage differs across Basler firmware generations: newer ones
        expose ``AutoExposureTimeUpperLimit``, older ones
        ``AutoExposureTimeAbsUpperLimit``. Missing nodes are skipped, since this
        is a best-effort tuning step and the camera still works without it.
        """
        if target_fps <= 0:
            return
        # Leave headroom for readout and transfer on top of the exposure itself.
        budget_us = (1_000_000.0 / target_fps) * 0.8
        for node_name in (
            "AutoExposureTimeUpperLimit",
            "AutoExposureTimeAbsUpperLimit",
        ):
            try:
                node = self._camera.__getattr__(node_name)
                if not node.IsWritable():
                    continue
                capped = max(node.GetMin(), min(budget_us, node.GetMax()))
                node.SetValue(capped)
            except Exception:  # noqa: BLE001 - node absent on this model
                continue
            _logger.info(
                "[%s] auto-exposure upper limit set to %.0f us for %d fps",
                self._camera_info.name,
                capped,
                target_fps,
            )
            return

    def _maximize_aoi(self) -> None:
        """Open the sensor window to its full extent.

        Offsets go first: a non-zero offset left over from a previous session
        caps how large the width/height can grow, so the AOI would silently stay
        small. Nodes absent on a model are skipped — this is best effort, and the
        software resize still produces the requested output size either way.
        """
        for node_name in ("OffsetX", "OffsetY"):
            try:
                node = self._camera.__getattr__(node_name)
                if node.IsWritable():
                    node.SetValue(node.GetMin())
            except Exception:  # noqa: BLE001 - node absent on this model
                continue

        for node_name in ("Width", "Height"):
            try:
                node = self._camera.__getattr__(node_name)
                if node.IsWritable():
                    node.SetValue(node.GetMax())
            except Exception:  # noqa: BLE001 - node absent on this model
                continue

        try:
            _logger.info(
                "[%s] sensor AOI set to %dx%d (full frame)",
                self._camera_info.name,
                self._camera.Width.GetValue(),
                self._camera.Height.GetValue(),
            )
        except Exception:  # noqa: BLE001 - logging must not break camera setup
            pass

    def _reset_binning(self) -> None:
        """Clear any binning left over from a previous session.

        Binning divides the width/height range the camera reports, so a stale
        factor would make :meth:`_maximize_aoi` open a smaller AOI and
        :meth:`_apply_binning` compound on top of it.
        """
        for node_name in ("BinningHorizontal", "BinningVertical"):
            try:
                node = self._camera.__getattr__(node_name)
                if node.IsWritable():
                    node.SetValue(node.GetMin())
            except Exception:  # noqa: BLE001 - node absent on this model
                continue

    def _apply_binning(self, resolution: tuple[int, int]) -> None:
        """Bin the sensor down toward *resolution* when the model supports it.

        Binning averages neighbouring pixels on the sensor, so it cuts the
        transferred frame size (and the per-frame resize cost) while improving
        the signal-to-noise ratio. Assumes binning is reset and the AOI is at
        full size (see :meth:`_reset_binning` / :meth:`_maximize_aoi`).

        One factor is applied to both axes: an asymmetric pair would distort the
        aspect ratio on the way to the sensor, and several models only accept
        matching horizontal/vertical values. The factor stays low enough that
        neither axis drops below the requested output, so the software resize
        never has to upscale.
        """
        out_w, out_h = int(resolution[0]), int(resolution[1])
        if out_w <= 0 or out_h <= 0:
            return

        axes = []
        for node_name, mode_name, native, target in (
            ("BinningHorizontal", "BinningHorizontalMode", "Width", out_w),
            ("BinningVertical", "BinningVerticalMode", "Height", out_h),
        ):
            try:
                node = self._camera.__getattr__(node_name)
                if not node.IsWritable():
                    return
                current = self._camera.__getattr__(native).GetValue()
            except Exception:  # noqa: BLE001 - node absent on this model
                return
            axes.append((node_name, mode_name, node, current, target))

        factor = min(
            min(int(current // target), int(node.GetMax()))
            for _, _, node, current, target in axes
        )
        if factor <= 1:
            return

        for node_name, mode_name, node, current, _ in axes:
            try:
                mode = self._camera.__getattr__(mode_name)
                if mode.IsWritable() and "Average" in mode.Symbolics:
                    mode.SetValue("Average")
            except Exception:  # noqa: BLE001 - mode node absent on this model
                pass
            try:
                node.SetValue(factor)
            except Exception as exc:  # noqa: BLE001 - keep the reason visible
                _logger.warning(
                    "[%s] could not set %s to %d: %s",
                    self._camera_info.name,
                    node_name,
                    factor,
                    exc,
                )
                continue
            _logger.info(
                "[%s] %s set to %d (%d px sensor -> ~%d px readout)",
                self._camera_info.name,
                node_name,
                factor,
                current,
                current // factor,
            )

    def _apply_resize(self, frame: np.ndarray) -> np.ndarray:
        """Scale *frame* to the configured output resolution.

        Returns the frame untouched when it already matches, so a camera whose
        AOI happens to equal the requested size pays no resize cost.
        """
        out_w, out_h = self._out_size
        if out_w <= 0 or out_h <= 0:
            return frame
        h, w = frame.shape[:2]
        if (w, h) == (out_w, out_h):
            return frame
        # INTER_AREA is the right kernel for downscaling (it averages the source
        # pixels instead of sampling one), which is the direction this always
        # goes now that the AOI is the full sensor.
        interp = (
            self._cv2.INTER_AREA if out_w * out_h < w * h else self._cv2.INTER_LINEAR
        )
        return self._cv2.resize(frame, (out_w, out_h), interpolation=interp)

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
