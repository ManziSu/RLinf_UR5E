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

import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

from rlinf.utils.logging import get_logger

_logger = get_logger()


@dataclass
class CameraInfo:
    """Descriptor for a single camera device."""

    name: str
    serial_number: str
    camera_type: str = "realsense"
    resolution: tuple[int, int] = (640, 480)
    fps: int = 15
    enable_depth: bool = False
    crop_region: Optional[tuple[float, float, float, float]] = None
    exposure_time_us: Optional[float] = None
    """Fixed exposure time in microseconds. ``None`` keeps auto exposure.

    Exposure time is a hard ceiling on frame rate (a 200 ms exposure cannot
    exceed 5 fps), so auto exposure on a dark scene can silently starve a
    control loop that expects a steady cadence. Pinning it trades brightness
    for a predictable frame rate."""


class BaseCamera(ABC):
    """Abstract base class for threaded camera capture.

    Subclasses must implement ``_read_frame`` (hardware-specific frame
    acquisition) and ``_close_device`` (hardware-specific cleanup).
    The threading, queue management, and public API (``open``, ``close``,
    ``get_frame``) are handled here.
    """

    #: Consecutive read failures tolerated before the capture thread gives up.
    #: GigE cameras drop the occasional frame under load; a single miss must not
    #: kill the thread, because a dead thread makes ``get_frame`` block until it
    #: times out on every later call.
    MAX_CONSECUTIVE_FAILURES = 30

    def __init__(self, camera_info: CameraInfo):
        self._camera_info = camera_info
        self._frame_queue: queue.Queue = queue.Queue()
        self._frame_capturing_thread = threading.Thread(
            target=self._capture_frames, daemon=True
        )
        self._frame_capturing_start = False
        # Set when the capture thread exits on its own so that ``get_frame`` can
        # fail fast with the reason instead of silently waiting for a timeout.
        self._capture_failed = False

    @property
    def name(self) -> str:
        return self._camera_info.name

    def open(self):
        """Start the background frame-capturing thread."""
        self._capture_failed = False
        self._frame_capturing_start = True
        if not self._frame_capturing_thread.is_alive():
            # A Thread object cannot be restarted, so reopening after a failure
            # needs a fresh one.
            self._frame_capturing_thread = threading.Thread(
                target=self._capture_frames, daemon=True
            )
        self._frame_capturing_thread.start()

    def close(self):
        """Stop the capture thread and release hardware resources."""
        self._frame_capturing_start = False
        self._close_device()
        if self._frame_capturing_thread.is_alive():
            self._frame_capturing_thread.join(timeout=2.0)

    def get_frame(self, timeout: float = 5) -> np.ndarray:
        """Return the most recent frame (blocks up to *timeout* seconds).

        Args:
            timeout: Maximum seconds to wait for a frame.

        Raises:
            RuntimeError: If the capture thread has died, so callers see the
                cause instead of a bare timeout on every subsequent call.
            queue.Empty: If no frame arrives within *timeout*.
        """
        assert self._frame_capturing_start, (
            "Frame capturing is not started. Call open() first."
        )
        if self._capture_failed:
            raise RuntimeError(
                f"[{self._camera_info.name}] capture thread has died; see the "
                "earlier _read_frame errors for the cause. The camera must be "
                "reopened before frames are available again."
            )
        return self._frame_queue.get(timeout=timeout)

    # ── internal ──────────────────────────────────────────────────────

    def _capture_frames(self):
        consecutive_failures = 0
        while self._frame_capturing_start:
            time.sleep(1 / self._camera_info.fps)
            try:
                has_frame, frame = self._read_frame()
            except Exception as e:
                has_frame = False
                reason = f"{type(e).__name__}: {e}"
            else:
                reason = "returned (False, None)"

            if not has_frame:
                # A shutdown in progress races with an in-flight read; that is
                # expected and not worth reporting.
                if not self._frame_capturing_start:
                    break
                consecutive_failures += 1
                if consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES:
                    _logger.error(
                        "[%s] _read_frame failed %d times in a row (%s) — "
                        "exiting capture thread.",
                        self._camera_info.name,
                        consecutive_failures,
                        reason,
                    )
                    self._capture_failed = True
                    break
                _logger.warning(
                    "[%s] _read_frame failed (%s); retrying (%d/%d).",
                    self._camera_info.name,
                    reason,
                    consecutive_failures,
                    self.MAX_CONSECUTIVE_FAILURES,
                )
                continue

            consecutive_failures = 0
            if not self._frame_queue.empty():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self._frame_queue.put(frame)

    @abstractmethod
    def _read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the camera hardware.

        Returns:
            ``(success, frame)`` where *frame* is a BGR ``uint8`` numpy array,
            or ``(False, None)`` on failure.
        """
        raise NotImplementedError

    @abstractmethod
    def _close_device(self) -> None:
        """Release hardware-specific resources (pipeline, SDK handle, …)."""
        raise NotImplementedError
