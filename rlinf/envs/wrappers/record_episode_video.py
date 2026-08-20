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

"""MP4 recording driven by the same pedal events as trajectory collection.

:class:`RecordEpisodeVideo` sits alongside
:class:`~rlinf.envs.wrappers.collect_episode.CollectEpisode` and consumes the
same ``info`` flags (``record_reset`` / ``pre_record`` / ``keyboard_event``), so
a recording starts and stops with the trajectory it belongs to instead of
tracking episode boundaries on its own.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import threading
from typing import Any, Optional

import gymnasium as gym
import numpy as np

from rlinf.utils.logging import get_logger

try:
    import torch
except ImportError:  # pragma: no cover - torch is a hard dep in practice
    torch = None

_EPISODE_DIR_RE = re.compile(r"^episode_(\d+)$")

# Sentinels for the writer thread's command queue.
_OPEN = "open"
_FRAME = "frame"
_CLOSE = "close"
_STOP = "stop"


def _next_episode_index(save_dir: str) -> int:
    """Return ``max(existing episode_<n>) + 1`` so resumed runs never overwrite.

    Counts directories rather than files because each episode gets its own
    directory (one MP4 per camera inside it).
    """
    if not os.path.isdir(save_dir):
        return 0
    max_idx = -1
    for entry in os.listdir(save_dir):
        m = _EPISODE_DIR_RE.match(entry)
        if m is not None and os.path.isdir(os.path.join(save_dir, entry)):
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


class _VideoWriterPool:
    """Background MP4 encoder.

    Encoding on the stepping thread would add tens of milliseconds per frame and
    show up directly as jitter in the teleop loop, so frames are handed to a
    single writer thread. One thread (rather than a pool) keeps frames of a given
    camera in order without extra sequencing.
    """

    def __init__(self, fps: int, queue_size: int = 256):
        self._fps = fps
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._writers: dict[str, Any] = {}
        self._logger = get_logger()
        self._dropped = 0
        self._thread = threading.Thread(
            target=self._run, name="record_episode_video", daemon=True
        )
        self._thread.start()

    def open(self, key: str, path: str) -> None:
        self._queue.put((_OPEN, key, path))

    def append(self, key: str, frame: np.ndarray) -> bool:
        """Queue one frame. Returns False when it was dropped (queue full).

        Dropping beats blocking: a stalled encoder must not stall the robot.
        """
        try:
            self._queue.put_nowait((_FRAME, key, frame))
            return True
        except queue.Full:
            self._dropped += 1
            if self._dropped % 100 == 1:
                self._logger.warning(
                    "record_episode_video: encoder is behind, dropped %d frame(s) "
                    "so far; consider a lower camera_resolution or fps",
                    self._dropped,
                )
            return False

    def close_all(self) -> None:
        """Finish every open file and wait until they are valid on disk."""
        done = threading.Event()
        self._queue.put((_CLOSE, done, None))
        done.wait()

    def shutdown(self) -> None:
        self.close_all()
        self._queue.put((_STOP, None, None))
        self._thread.join(timeout=10.0)

    def _run(self) -> None:
        while True:
            cmd, a, b = self._queue.get()
            if cmd == _STOP:
                self._close_writers()
                return
            if cmd == _OPEN:
                self._open_writer(a, b)
            elif cmd == _FRAME:
                self._append_frame(a, b)
            elif cmd == _CLOSE:
                self._close_writers()
                a.set()

    def _open_writer(self, key: str, path: str) -> None:
        import imageio

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._writers[key] = imageio.get_writer(
                path, fps=self._fps, macro_block_size=None
            )
        except Exception as exc:  # noqa: BLE001 - a failed video must not stop collection
            self._logger.error("Failed to open video %s: %s", path, exc)

    def _append_frame(self, key: str, frame: np.ndarray) -> None:
        writer = self._writers.get(key)
        if writer is None:
            return
        try:
            writer.append_data(frame)
        except Exception as exc:  # noqa: BLE001 - drop the stream, keep collecting
            self._logger.error("Failed to append to video %s: %s", key, exc)
            self._writers.pop(key, None)

    def _close_writers(self) -> None:
        for key, writer in list(self._writers.items()):
            try:
                writer.close()
            except Exception as exc:  # noqa: BLE001
                self._logger.error("Failed to close video %s: %s", key, exc)
        self._writers.clear()


class RecordEpisodeVideo(gym.Wrapper):
    """Record one MP4 per camera for each pedal-delimited episode.

    Recording follows the trajectory collection exactly, because both read the
    same per-step ``info`` flags produced by
    :class:`~rlinf.envs.realworld.common.wrappers.keyboard_start_end_wrapper.KeyboardStartEndWrapper`:

    * ``v`` sets ``record_reset`` — start a fresh recording (or restart after an
      abort).
    * frames with ``pre_record`` set are outside an episode and are skipped, so
      idle time between episodes never lands in a file.
    * ``n`` sets ``keyboard_event == "end_success"`` and terminates the step;
      that frame is written and the file is closed.
    * ``v`` during a recording aborts: the partial directory is deleted, matching
      ``CollectEpisode`` dropping the buffer.

    Files are laid out one directory per episode, under a separate root from the
    dataset::

        <save_dir>/episode_000/<camera>.mp4

    Args:
        env: Environment to wrap. Must be stepped with a single env (``num_envs``
            of 1), which is what the real-world teleop path uses.
        save_dir: Root directory for the MP4 output.
        fps: Frame rate written into the MP4 container. Should match the
            collection ``fps`` so video and trajectory play back in step.
        only_success: When True, keep only recordings that ended via ``n``
            (success). Episodes that end any other way are deleted, mirroring
            ``CollectEpisode``'s ``only_success``.
        bgr_to_rgb: Convert BGR frames (what every camera backend here returns)
            to RGB before encoding. Leave True unless frames are already RGB.
        resume: When True, continue numbering after existing ``episode_<n>``
            directories instead of starting at 0.
    """

    def __init__(
        self,
        env: gym.Env,
        save_dir: str,
        fps: int = 10,
        only_success: bool = True,
        bgr_to_rgb: bool = True,
        resume: bool = True,
        camera_names: Optional[dict[str, str]] = None,
        main_image_key: Optional[str] = None,
    ):
        if isinstance(env, gym.Env):
            super().__init__(env)
        else:
            self.env = env

        self.save_dir = save_dir
        self.fps = int(fps)
        self.only_success = bool(only_success)
        self.bgr_to_rgb = bool(bgr_to_rgb)
        self.logger = get_logger()

        # Mapping: serial/id → camera_name. If provided, we'll use raw camera
        # names in filenames rather than LeRobot feature keys.
        self._camera_names = camera_names or {}
        self._main_image_key = main_image_key
        # Reverse mapping: feature_key → camera_name (built lazily in _extract_frames).
        self._feature_to_camera: dict[str, str] = {}

        os.makedirs(self.save_dir, exist_ok=True)
        self._episode_idx = _next_episode_index(self.save_dir) if resume else 0

        self._pool = _VideoWriterPool(self.fps)
        self._recording = False
        self._episode_dir: Optional[str] = None
        self._open_keys: set[str] = set()
        self._frames_written = 0
        self._closed = False

    def reset(self, *, seed=None, options=None):
        """Reset the env, discarding any recording still in progress."""
        # A reset mid-recording means the episode never reached ``n``, so the
        # partial file has no trajectory to pair with.
        self._abort_recording()
        try:
            return self.env.reset(seed=seed, options=options)
        except TypeError:
            return self.env.reset()

    def step(self, action, **kwargs):
        """Step the env and record the frame when inside an episode."""
        obs, reward, terminated, truncated, info = self.env.step(action, **kwargs)
        try:
            self._handle_step(obs, info, terminated, truncated)
        except Exception as exc:  # noqa: BLE001 - recording is never worth a crash
            self.logger.error("record_episode_video: %s", exc)
        return obs, reward, terminated, truncated, info

    def _handle_step(self, obs, info, terminated, truncated) -> None:
        """Drive the recording state machine from this step's flags."""
        event = self._scalar_info(info, "keyboard_event")
        record_reset = self._flag(info, "record_reset")
        pre_record = self._flag(info, "pre_record")

        # ``record_reset`` covers both "start" and "abort"; ``pre_record`` is what
        # distinguishes them (abort leaves the wrapper outside an episode).
        if record_reset:
            self._abort_recording()
            if not pre_record:
                self._start_recording()
            return

        if pre_record or not self._recording:
            return

        self._write_frame(obs)

        ended_success = event == "end_success"
        if ended_success:
            self._finish_recording(success=True)
        elif self._flag_any(terminated) or self._flag_any(truncated):
            # Timeout or an env-side termination: the trajectory side either drops
            # it (only_success) or keeps it, and we follow the same rule.
            self._finish_recording(success=False)

    def _start_recording(self) -> None:
        """Open a directory for the next episode; files open on the first frame."""
        self._episode_dir = os.path.join(
            self.save_dir, f"episode_{self._episode_idx:03d}"
        )
        os.makedirs(self._episode_dir, exist_ok=True)
        self._open_keys = set()
        self._frames_written = 0
        self._recording = True
        self.logger.info(f"[video] recording -> {self._episode_dir}")

    def _finish_recording(self, success: bool) -> None:
        """Close the files, then keep or drop the directory."""
        if not self._recording:
            return
        episode_dir = self._episode_dir
        frames = self._frames_written
        self._recording = False
        self._episode_dir = None
        self._open_keys = set()
        self._frames_written = 0

        self._pool.close_all()

        if episode_dir is None:
            return
        # An empty or dropped episode leaves a directory behind that would be
        # mistaken for real data (and would consume an index).
        if frames == 0 or (self.only_success and not success):
            shutil.rmtree(episode_dir, ignore_errors=True)
            reason = "no frames" if frames == 0 else "not a success"
            self.logger.info(f"[video] discarded {episode_dir} ({reason})")
            return

        self._episode_idx += 1
        self.logger.info(f"[video] saved {episode_dir} ({frames} frames)")

    def _abort_recording(self) -> None:
        """Drop an in-progress recording, deleting its partial files."""
        if not self._recording:
            return
        episode_dir = self._episode_dir
        self._recording = False
        self._episode_dir = None
        self._open_keys = set()
        self._frames_written = 0
        self._pool.close_all()
        if episode_dir is not None:
            shutil.rmtree(episode_dir, ignore_errors=True)
            self.logger.info(f"[video] aborted {episode_dir}")

    def _write_frame(self, obs) -> None:
        """Queue this step's camera frames, opening files on first use."""
        frames = self._extract_frames(obs)
        if not frames:
            return
        queued = False
        for name, frame in frames.items():
            if name not in self._open_keys:
                self._pool.open(name, os.path.join(self._episode_dir, f"{name}.mp4"))
                self._open_keys.add(name)
            queued = self._pool.append(name, frame) or queued
        if queued:
            self._frames_written += 1

    def _extract_frames(self, obs) -> dict[str, np.ndarray]:
        """Pull per-camera HWC frames out of an observation.

        Handles the wrapped layout produced by
        :class:`~rlinf.envs.realworld.realworld_env.RealWorldEnv`
        (``main_images`` ``[1, H, W, C]`` plus ``extra_view_images``
        ``[1, N, H, W, C]``) as well as a raw ``frames`` dict keyed by camera
        name.

        When ``camera_names`` and ``main_image_key`` are provided at init, file
        names match the original camera identifiers (e.g., wrist_0, wrist_1).
        Otherwise, names follow LeRobot feature keys (image, extra_view_image-N).
        """
        if not isinstance(obs, dict):
            return {}

        out: dict[str, np.ndarray] = {}

        # Raw frames dict bypasses the renaming.
        if "frames" in obs and isinstance(obs["frames"], dict):
            for name, frame in obs["frames"].items():
                img = self._to_frame(frame)
                if img is not None:
                    out[str(name)] = img
            return out

        # Build the feature→camera mapping lazily on first use.
        if self._camera_names and not self._feature_to_camera:
            self._build_feature_mapping()

        main = self._to_frame(obs.get("main_images", obs.get("image")))
        if main is not None:
            key = self._feature_to_camera.get("image", "image")
            out[key] = main

        extra = obs.get("extra_view_images", obs.get("extra_view_image"))
        if extra is not None:
            arr = self._to_numpy(extra)
            if arr is not None:
                # [1, N, H, W, C] from the vector env; [N, H, W, C] unbatched.
                if arr.ndim == 5:
                    arr = arr[0]
                if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
                    for i in range(arr.shape[0]):
                        img = self._to_frame(arr[i])
                        if img is not None:
                            feature_key = f"extra_view_image-{i}"
                            key = self._feature_to_camera.get(feature_key, feature_key)
                            out[key] = img
                else:
                    img = self._to_frame(arr)
                    if img is not None:
                        key = self._feature_to_camera.get("extra_view_image", "extra_view_image")
                        out[key] = img
        return out

    def _build_feature_mapping(self) -> None:
        """Reconstruct feature→camera name mapping from camera_names and main_image_key.

        RealWorldEnv renames self.main_image_key → "main_images" (LeRobot "image"),
        and stacks the rest into "extra_view_images" (extra_view_image-0, -1, ...).
        This method reverses that to get the original camera names back.
        """
        if not self._camera_names or not self._main_image_key:
            return

        # All camera names, sorted so extra_view order is deterministic.
        all_names = sorted(self._camera_names.values())
        if self._main_image_key in all_names:
            self._feature_to_camera["image"] = self._main_image_key
            all_names.remove(self._main_image_key)

        # Remaining cameras become extra_view_image-0, -1, ... in sorted order.
        for i, name in enumerate(all_names):
            self._feature_to_camera[f"extra_view_image-{i}"] = name

    def _to_frame(self, value) -> Optional[np.ndarray]:
        """Normalize one image into an encoder-ready ``uint8`` HWC RGB array."""
        arr = self._to_numpy(value)
        if arr is None:
            return None
        # Strip leading singleton (batch) axes until an HWC image is left.
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
            return None
        if arr.dtype != np.uint8:
            # Float images are conventionally in [0, 1] here; anything larger is
            # already pixel-valued and only needs clipping.
            arr = np.asarray(arr, dtype=np.float32)
            if np.nanmax(arr, initial=0.0) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if self.bgr_to_rgb:
            arr = arr[..., ::-1]
        return np.ascontiguousarray(arr)

    @staticmethod
    def _to_numpy(value) -> Optional[np.ndarray]:
        if value is None:
            return None
        if torch is not None and isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return value
        try:
            return np.asarray(value)
        except Exception:  # noqa: BLE001 - not image-like
            return None

    @staticmethod
    def _scalar_info(info: Any, key: str) -> Optional[str]:
        """Read a per-env string flag from ``info`` (list or bare value)."""
        if not isinstance(info, dict) or key not in info:
            return None
        value = info[key]
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return None
            value = value[0]
        return value if isinstance(value, str) else None

    @staticmethod
    def _flag(info: Any, key: str) -> bool:
        """Read a per-env bool flag (scalar / 0-d / size-1 array all OK)."""
        if not isinstance(info, dict) or info.get(key) is None:
            return False
        return bool(np.asarray(info[key]).any())

    @staticmethod
    def _flag_any(value) -> bool:
        if value is None:
            return False
        if torch is not None and isinstance(value, torch.Tensor):
            return bool(value.any().item())
        return bool(np.asarray(value).any())

    def close(self):
        """Drop any partial recording, stop the encoder, then close the env."""
        if not self._closed:
            self._closed = True
            self._abort_recording()
            self._pool.shutdown()
        if hasattr(self.env, "close"):
            return self.env.close()
        return None
