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
import time

import hydra
import numpy as np
import torch
from tqdm import tqdm

from rlinf.data.schema.embodied_trajectory_builder import EmbodiedTrajectoryBuilder
from rlinf.data.schema.embodied_types import (
    ChunkStepResult,
)
from rlinf.data.storage.replay import TrajectoryReplayBuffer
from rlinf.envs.realworld.realworld_env import RealWorldEnv
from rlinf.scheduler import Cluster, ComponentPlacement, Worker


class DataCollector(Worker):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.num_data_episodes = cfg.runner.num_data_episodes
        self.total_cnt = 0
        override_cfg = cfg.env.eval.get("override_cfg", {})
        self.manual_episode_control_only = bool(
            override_cfg.get("manual_episode_control_only", False)
        )
        self.env = RealWorldEnv(
            cfg.env.eval,
            num_envs=1,
            seed_offset=0,
            total_num_processes=1,
            worker_info=self.worker_info,
        )

        dc_cfg = cfg.env.eval.get("data_collection")

        # Video goes on first so it sits *inside* CollectEpisode: both read the
        # same per-step info, so a clip and its trajectory start and stop on the
        # same frame.
        vid_cfg = cfg.env.eval.get("episode_video")
        self._video_save_dir = None
        if vid_cfg and vid_cfg.get("enabled", False):
            from rlinf.envs.wrappers import RecordEpisodeVideo

            self._video_save_dir = vid_cfg.save_dir
            dc_fps = dc_cfg.get("fps", 10) if dc_cfg else 10

            # Extract camera_names and main_image_key from env config to preserve
            # original camera identifiers in video filenames.
            camera_names = None
            main_image_key = None
            if hasattr(cfg.env.eval, "override_cfg"):
                override = cfg.env.eval.override_cfg
                camera_names = getattr(override, "camera_names", None)
                main_image_key = getattr(override, "main_image_key", None)

            self.env = RecordEpisodeVideo(
                self.env,
                save_dir=vid_cfg.save_dir,
                fps=vid_cfg.get("fps", dc_fps),
                only_success=vid_cfg.get("only_success", True),
                bgr_to_rgb=vid_cfg.get("bgr_to_rgb", True),
                resume=bool(vid_cfg.get("resume", True)),
                camera_names=camera_names,
                main_image_key=main_image_key,
            )
            self.log_info(f"[video] recording episodes to: {vid_cfg.save_dir}")

        if dc_cfg and getattr(dc_cfg, "enabled", False):
            from rlinf.envs.wrappers import CollectEpisode

            self.env = CollectEpisode(
                self.env,
                save_dir=dc_cfg.save_dir,
                export_format=dc_cfg.get("export_format", "pickle"),
                robot_type=dc_cfg.get("robot_type", "panda"),
                fps=dc_cfg.get("fps", 10),
                only_success=dc_cfg.get("only_success", False),
                finalize_interval=dc_cfg.get("finalize_interval", 100),
                resume=bool(dc_cfg.get("resume", False)),
            )
            self._preexisting_success = int(
                getattr(self.env, "preexisting_episode_count", 0)
            )
            if self._preexisting_success:
                self.log_info(
                    f"[resume] {self._preexisting_success} pre-existing episodes; "
                    f"continuing toward {self.num_data_episodes}"
                )
        else:
            self._preexisting_success = 0

        # Read from the wrapped action space so GripperCloseEnv / dual-arm all just work.
        self.action_dim = int(self.env.action_space.shape[-1])

        # The ``.pt`` replay buffer duplicates every frame already written by the
        # CollectEpisode wrapper, so runs that only consume the wrapper's output
        # (e.g. LeRobot datasets for SFT) can skip it and save the disk.
        self.save_pt_trajectories = bool(
            self.cfg.runner.get("save_pt_trajectories", True)
        )
        if self.save_pt_trajectories:
            buffer_path = os.path.join(self.cfg.runner.logger.log_path, "demos")
            self.log_info(f"Initializing ReplayBuffer at: {buffer_path}")

            self.buffer = TrajectoryReplayBuffer(
                seed=self.cfg.seed if hasattr(self.cfg, "seed") else 1234,
                enable_cache=False,
                auto_save=True,
                auto_save_path=buffer_path,
                trajectory_format="pt",
            )
        else:
            self.buffer = None
            self.log_info(
                "save_pt_trajectories=False: skipping the .pt replay buffer; "
                "episodes are written only by the data_collection wrapper."
            )

        # Where the wrapper writes, for the completion message when the .pt
        # buffer is the disabled path.
        self._wrapper_save_dir = (
            dc_cfg.save_dir if dc_cfg and getattr(dc_cfg, "enabled", False) else None
        )

        # Outer rate limiter for envs that don't self-pace (e.g. direct-stream).
        fps = dc_cfg.get("fps") if dc_cfg else None
        self._target_step_period = 1.0 / float(fps) if fps else None

    @classmethod
    def _flag_from_info(cls, info, key: str) -> bool:
        """Read a per-env bool flag out of ``info`` (scalar, list, or tensor).

        On an auto-reset step the wrapper flags live under ``final_info``, so
        fall back to that rather than silently reporting False.
        """
        if key not in info:
            final_info = info.get("final_info") if isinstance(info, dict) else None
            if isinstance(final_info, dict):
                return cls._flag_from_info(final_info, key)
            return False
        val = info[key]
        if isinstance(val, torch.Tensor):
            return bool(val.any().item())
        if isinstance(val, np.ndarray):
            return bool(val.any())
        if isinstance(val, (list, tuple)):
            return any(bool(v) for v in val)
        return bool(val)

    def _process_obs(self, obs):
        """Reshape env obs into the dict EmbodiedTrajectoryBuilder expects."""
        if not self.cfg.runner.record_task_description:
            obs.pop("task_descriptions", None)

        ret_obs = {}
        for key, val in obs.items():
            # Handle string fields, lists, and numpy arrays containing strings
            if isinstance(val, (str, list)):
                ret_obs[key] = val
                continue

            # Handle numpy arrays that contain objects (strings)
            if isinstance(val, np.ndarray) and val.dtype == np.object_:
                ret_obs[key] = val  # Keep as is, don't convert to tensor
                continue

            if isinstance(val, np.ndarray):
                val = torch.from_numpy(val)
            val = val.cpu()
            if key == "images":
                ret_obs["main_images"] = val.clone()
            else:
                ret_obs[key] = val.clone()
        return ret_obs

    def run(self):
        obs, _ = self.env.reset()
        # Seed from preexisting episodes so resume bar + stop target line up.
        success_cnt = self._preexisting_success
        if success_cnt >= self.num_data_episodes:
            self.log_info(f"[resume] target {self.num_data_episodes} already met.")
            self.env.close()
            return
        progress_bar = tqdm(
            total=self.num_data_episodes,
            initial=success_cnt,
            desc="Collecting Data Episodes:",
        )

        current_rollout = EmbodiedTrajectoryBuilder(
            max_episode_length=self.cfg.env.eval.max_episode_steps,
        )

        current_obs_processed = self._process_obs(obs)

        while success_cnt < self.num_data_episodes:
            iter_start = time.perf_counter()
            # Teleop wrapper overrides this via info["intervene_action"].
            action = np.zeros((1, self.action_dim))
            next_obs, reward, terminated, truncated, info = self.env.step(action)

            # ``kb_phase is None`` ⇒ no keyboard wrapper attached → upstream "record every step".
            kb_event = info["keyboard_event"][0] if "keyboard_event" in info else None
            kb_phase = info["keyboard_phase"][0] if "keyboard_phase" in info else None
            if kb_event:
                self.log_info(f"[keyboard] {kb_event}")

            # 'x' twice in the keyboard wrapper: stop after this step, keeping
            # every episode already written.
            exit_requested = self._flag_from_info(info, "exit_requested")

            # 'r' twice in the keyboard wrapper: reset arm to home pose.
            home_reset_requested = self._flag_from_info(info, "home_reset_requested")
            if home_reset_requested:
                self.log_info("🏠 执行home姿态重置...")
                # Note: The wrapper auto-clears _home_reset_confirmed after setting
                # info["home_reset_requested"], so this only triggers once per double-tap.

                # Trigger a full environment reset (same as episode end)
                # This will call UR5eEnv.reset() -> go_to_rest() in the remote process
                try:
                    obs, _ = self.env.reset()
                    current_obs_processed = self._process_obs(obs)
                    # Rebuild rollout since we're at a new starting point
                    current_rollout = EmbodiedTrajectoryBuilder(
                        max_episode_length=self.cfg.env.eval.max_episode_steps,
                    )
                    self.log_info("✅ 机械臂已重置到home姿态")
                except Exception as e:
                    self.log_info(f"❌ home重置失败: {e}")

            if "intervene_action" in info:
                action = info["intervene_action"]

            next_obs_processed = self._process_obs(next_obs)

            terminated_tensor = terminated.unsqueeze(1)
            truncated_tensor = truncated.unsqueeze(1)
            done_tensor = terminated_tensor | truncated_tensor
            done = bool(done_tensor.any().item())

            action_tensor = torch.as_tensor(action, dtype=torch.float32)
            reward_tensor = reward.float().unsqueeze(1)

            step_result = ChunkStepResult(
                actions=action_tensor,
                rewards=reward_tensor,
                dones=done_tensor,
                terminations=terminated_tensor,
                truncations=truncated_tensor,
                forward_inputs={"action": action_tensor},
            )

            # Rebuild rollout on rec-start or abort; ``restart`` kept for older wrappers.
            if kb_event in ("start", "restart", "abort"):
                current_rollout = EmbodiedTrajectoryBuilder(
                    max_episode_length=self.cfg.env.eval.max_episode_steps,
                )
            if kb_phase in (None, "rec"):
                current_rollout.append_step_result(step_result)
                current_rollout.append_transitions(
                    curr_obs=current_obs_processed, next_obs=next_obs_processed
                )

            obs = next_obs
            current_obs_processed = next_obs_processed

            if done:
                r_val = (
                    reward[0]
                    if hasattr(reward, "__getitem__") and len(reward) > 0
                    else reward
                )
                if isinstance(r_val, torch.Tensor):
                    r_val = r_val.item()

                manual_done = False
                if "manual_done" in info:
                    md = info["manual_done"]
                    if hasattr(md, "__getitem__") and len(md) > 0:
                        manual_done = bool(md[0])
                    else:
                        manual_done = bool(md)

                self.total_cnt += 1
                if self.manual_episode_control_only:
                    save_episode = bool(manual_done)
                else:
                    save_episode = bool(r_val >= 0.5 or manual_done)

                if save_episode:
                    success_cnt += 1

                    self.log_info(
                        f"Success (reward={r_val}, manual_done={manual_done}). "
                        f"Total: {success_cnt}/{self.num_data_episodes}"
                    )

                    if self.buffer is not None:
                        trajectory = current_rollout.to_trajectory()
                        trajectory.intervene_flags = torch.ones_like(
                            trajectory.intervene_flags
                        )
                        self.buffer.add_trajectories([trajectory])

                    progress_bar.update(1)
                else:
                    self.log_info(
                        f"Episode ended (reward={r_val:.2f}). "
                        f"Discarded. Total success: {success_cnt}/{self.num_data_episodes}"
                    )

                reset_options = None
                if exit_requested or success_cnt >= self.num_data_episodes:
                    reset_options = {"skip_wait_for_start": True}
                obs, _ = self.env.reset(options=reset_options)
                current_obs_processed = self._process_obs(obs)
                current_rollout = EmbodiedTrajectoryBuilder(
                    max_episode_length=self.cfg.env.eval.max_episode_steps,
                )

            if exit_requested:
                # An episode still in the 'rec' phase never reached its 'n' end,
                # so it is dropped here exactly as an abort would drop it.
                if not done and kb_phase == "rec":
                    self.log_info(
                        "Early exit: discarding the in-progress recording "
                        "(it was never ended with 'n')."
                    )
                self.log_info(
                    f"Early exit requested via keyboard. Collected "
                    f"{success_cnt}/{self.num_data_episodes} episodes."
                )
                break

            # Pin loop period; on ``done`` env.reset usually exceeds it → sleep_for≤0 no-ops.
            if self._target_step_period is not None:
                elapsed = time.perf_counter() - iter_start
                sleep_for = self._target_step_period - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)

        if self.buffer is not None:
            self.buffer.close()
            self.log_info(
                f"Finished. Demos saved in: {os.path.join(self.cfg.runner.logger.log_path, 'demos')}"
            )
        else:
            self.log_info(
                f"Finished. Episodes saved in: {self._wrapper_save_dir}"
                if self._wrapper_save_dir
                else "Finished, but nothing was written: both the .pt buffer and "
                "the data_collection wrapper are disabled."
            )
        if self._video_save_dir:
            self.log_info(f"Episode videos saved in: {self._video_save_dir}")
        # Closing flushes the last MP4 and the lerobot writer, so it must happen
        # after the messages above are already out.
        self.env.close()


@hydra.main(
    version_base="1.1", config_path="config", config_name="realworld_collect_data"
)
def main(cfg):
    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = ComponentPlacement(cfg, cluster)
    env_placement = component_placement.get_strategy("env")
    collector = DataCollector.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=env_placement
    )
    collector.run().wait()


if __name__ == "__main__":
    main()
