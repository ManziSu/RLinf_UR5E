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

import os
import queue
import re
import subprocess
import threading
import time
import warnings
from typing import Optional

import cv2
import numpy as np

try:
    from Xlib import X, display as xdisplay
    from Xlib.error import DisplayError
    _HAS_XLIB = True
except ImportError:
    _HAS_XLIB = False

_WINDOW_NAME = "Cameras"

# Fraction of the screen the stacked view may occupy, leaving room for the
# window decorations and any panels.
_SCREEN_FRACTION = 0.9

_FALLBACK_SCREEN_SIZE = (1920, 1080)


def _detect_screen_size() -> tuple[int, int]:
    """Return the primary screen size as ``(width, height)`` in pixels.

    Falls back to :data:`_FALLBACK_SCREEN_SIZE` when ``xrandr`` is unavailable
    or unparsable, which keeps the player usable on minimal X setups.
    """
    try:
        out = subprocess.run(
            ["xrandr", "--current"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return _FALLBACK_SCREEN_SIZE

    for line in out.splitlines():
        if " connected" not in line:
            continue
        match = re.search(r"(\d+)x(\d+)\+\d+\+\d+", line)
        if match:
            return int(match.group(1)), int(match.group(2))
    return _FALLBACK_SCREEN_SIZE


def _find_managed_window(disp, root, window_name: str):
    """Return the WM-managed X window titled ``window_name``, or None.

    Must consult ``_NET_CLIENT_LIST`` rather than walking the tree by title.
    Under a reparenting WM (mutter/GNOME, KWin) the client window is wrapped in
    a decoration frame that inherits the title, and a depth-first search hits
    the frame first. The frame has no ``WM_STATE`` and is absent from
    ``_NET_CLIENT_LIST``, so a ``_NET_WM_STATE`` ClientMessage aimed at it is
    silently discarded -- the failure mode this helper exists to avoid.
    """
    net_client_list = disp.intern_atom("_NET_CLIENT_LIST")
    prop = root.get_full_property(net_client_list, X.AnyPropertyType)
    if prop is None:
        return None
    for wid in prop.value:
        win = disp.create_resource_object("window", wid)
        try:
            if win.get_wm_name() == window_name:
                return win
        except Exception:  # noqa: BLE001 - window may vanish mid-iteration
            continue
    return None


def _set_window_always_on_top(window_name: str) -> None:
    """Set X11 window to always on top using EWMH protocol.

    OpenCV's WND_PROP_TOPMOST is often a no-op in Qt builds. This uses Xlib
    to directly set _NET_WM_STATE_ABOVE, which works across most X11 window
    managers (GNOME, KDE, XFCE, etc.).
    """
    if not _HAS_XLIB:
        return

    try:
        disp = xdisplay.Display()
        root = disp.screen().root

        # The window only enters _NET_CLIENT_LIST once the WM has adopted it,
        # which happens asynchronously after the first imshow maps it.
        #
        # Wait with cv2.waitKey rather than time.sleep. The window advertises
        # _NET_WM_PING, and cv2's Qt event loop can only answer those pings while
        # waitKey pumps it. Sleeping here leaves a mapped window that ignores
        # pings, which is what makes the WM grey it out as "not responding".
        win = None
        for attempt in range(20):  # up to 2 seconds total
            cv2.waitKey(100)
            win = _find_managed_window(disp, root, window_name)
            if win:
                print(f"[VideoPlayer] Found window '{window_name}' after {attempt+1} attempts")
                break

        if not win:
            print(f"[VideoPlayer] Warning: Could not find window '{window_name}' to set always-on-top")
            disp.close()
            return

        # Set _NET_WM_STATE_ABOVE using client message (more reliable than change_property)
        net_wm_state = disp.intern_atom('_NET_WM_STATE')
        state_above = disp.intern_atom('_NET_WM_STATE_ABOVE')

        # Send a client message to the window manager
        from Xlib.protocol import event
        ev = event.ClientMessage(
            window=win,
            client_type=net_wm_state,
            data=(32, [1, state_above, 0, 0, 0])  # 1 = _NET_WM_STATE_ADD
        )

        mask = X.SubstructureRedirectMask | X.SubstructureNotifyMask
        root.send_event(ev, event_mask=mask)
        disp.sync()

        # Read the state back: the WM applies the request asynchronously and may
        # decline it outright, so an unconditional success log would hide that.
        applied = False
        for _ in range(10):
            cv2.waitKey(50)  # keeps answering _NET_WM_PING while we wait
            prop = win.get_full_property(net_wm_state, X.AnyPropertyType)
            if prop is not None and state_above in prop.value:
                applied = True
                break
        disp.close()
        if applied:
            print(f"[VideoPlayer] Set window '{window_name}' to always-on-top")
        else:
            print(
                f"[VideoPlayer] Warning: window manager did not apply "
                f"always-on-top to '{window_name}'"
            )
    except (DisplayError, Exception) as e:
        print(f"[VideoPlayer] Failed to set always-on-top: {e}")
        pass


class VideoPlayer:
    """Display stacked camera frames in a single resizable OpenCV window.

    Frames are concatenated vertically and downscaled to fit the screen, so the
    view stays fully visible regardless of how many cameras are attached.
    """

    def __init__(
        self, enable: bool = True, max_size: Optional[tuple[int, int]] = None
    ):
        """Initialize the player.

        Args:
            enable: When False the player is a no-op; ``put_frame`` drops frames.
            max_size: Optional ``(width, height)`` cap for the displayed image.
                Defaults to a fraction of the detected screen size.
        """
        self.queue = queue.Queue()
        self.is_running = False
        self._run_thread = None
        self._max_size = max_size
        if not enable:
            return
        self._run_thread = threading.Thread(target=self._play, daemon=True)
        self._run_thread.start()

    def put_frame(self, frame):
        if self.is_running:
            self.queue.put(frame)

    def stop(self):
        """Signal the playback thread to exit and close the display window."""
        if not self.is_running:
            return
        self.is_running = False
        self.queue.put(None)  # sentinel that breaks the playback loop
        if self._run_thread is not None:
            self._run_thread.join(timeout=2)

    @staticmethod
    def _stack_views(
        views: list[np.ndarray], max_size: tuple[int, int]
    ) -> Optional[np.ndarray]:
        """Concatenate camera views along whichever axis wastes less screen space.

        Stacking along a single axis multiplies that dimension by the number of
        cameras, so the choice decides how much the result must shrink to fit.
        Picks the axis that yields the larger post-fit scale; ties go to the
        vertical layout that single-camera setups have always used.

        Returns None when there is nothing to show.
        """
        views = [v for v in views if v is not None and v.size > 0]
        if not views:
            return None
        if len(views) == 1:
            return views[0]

        max_w, max_h = max_size
        heights = [v.shape[0] for v in views]
        widths = [v.shape[1] for v in views]

        # Vertical: widths must match, so scale each to the narrowest view.
        v_w = min(widths)
        v_h = sum(int(round(h * v_w / w)) for h, w in zip(heights, widths))
        # Horizontal: heights must match, so scale each to the shortest view.
        h_h = min(heights)
        h_w = sum(int(round(w * h_h / h)) for w, h in zip(widths, heights))

        v_scale = min(max_w / max(v_w, 1), max_h / max(v_h, 1))
        h_scale = min(max_w / max(h_w, 1), max_h / max(h_h, 1))

        if h_scale > v_scale:
            resized = [
                v
                if v.shape[0] == h_h
                else cv2.resize(
                    v,
                    (max(int(round(v.shape[1] * h_h / v.shape[0])), 1), h_h),
                    interpolation=cv2.INTER_AREA,
                )
                for v in views
            ]
            return np.concatenate(resized, axis=1)

        resized = [
            v
            if v.shape[1] == v_w
            else cv2.resize(
                v,
                (v_w, max(int(round(v.shape[0] * v_w / v.shape[1])), 1)),
                interpolation=cv2.INTER_AREA,
            )
            for v in views
        ]
        return np.concatenate(resized, axis=0)

    @staticmethod
    def _fit_to_screen(frame: np.ndarray, max_size: tuple[int, int]) -> np.ndarray:
        """Downscale ``frame`` to fit within ``max_size``, preserving aspect ratio.

        Stacking N camera views multiplies the height by N, which easily exceeds
        the screen and pushes the lower views out of view. Frames already within
        the budget are returned untouched (never upscaled).
        """
        height, width = frame.shape[:2]
        max_w, max_h = max_size
        if height <= 0 or width <= 0:
            return frame
        scale = min(max_w / width, max_h / height, 1.0)
        if scale >= 1.0:
            return frame
        return cv2.resize(
            frame,
            (max(int(width * scale), 1), max(int(height * scale), 1)),
            interpolation=cv2.INTER_AREA,
        )

    def _play(self):
        if os.environ.get("DISPLAY") is None:
            warnings.warn(
                "No display found. VideoPlayer will not run. Set DISPLAY environment variable to enable."
            )
            return

        if self._max_size is None:
            screen_w, screen_h = _detect_screen_size()
            self._max_size = (
                int(screen_w * _SCREEN_FRACTION),
                int(screen_h * _SCREEN_FRACTION),
            )

        window_created = False
        self.is_running = True
        while True:
            img_array = self.queue.get()  # retrieve an image from the queue
            if img_array is None:  # None is our signal to exit
                break

            views = [v for k, v in img_array.items() if "full" not in k]
            frame = self._stack_views(views, self._max_size)
            if frame is None:
                continue

            first_frame = not window_created
            if first_frame:
                # Created on the first frame, in this thread: OpenCV's Qt
                # backend binds its event loop to the creating thread, and
                # creating the window before any imshow/waitKey pumps that loop
                # makes teardown warn about cross-thread timers.
                cv2.namedWindow(_WINDOW_NAME, cv2.WINDOW_NORMAL)

                # Set initial window size to be larger (50% of max size)
                init_w = int(self._max_size[0] * 0.5)
                init_h = int(self._max_size[1] * 0.5)
                cv2.resizeWindow(_WINDOW_NAME, init_w, init_h)

                window_created = True

            cv2.imshow(_WINDOW_NAME, self._fit_to_screen(frame, self._max_size))
            cv2.waitKey(1)

            if first_frame:
                # Raised only after the window has real content and the event
                # loop has been pumped once, so it can answer _NET_WM_PING
                # while the always-on-top handshake waits on the WM.
                _set_window_always_on_top(_WINDOW_NAME)

        if window_created:
            cv2.destroyWindow(_WINDOW_NAME)
            cv2.waitKey(1)  # let the backend process the destroy event
