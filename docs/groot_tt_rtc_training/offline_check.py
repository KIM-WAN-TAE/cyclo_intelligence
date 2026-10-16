"""Replay a saved observation through native TT-RTC without a robot connection."""

import argparse
import json
from pathlib import Path

import numpy as np

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.types import ModalityConfig

from prepare import modality


def load_observation(dataset, episode, frame):
    loader = LeRobotEpisodeLoader(dataset, {
        key: ModalityConfig(**value) for key, value in modality().items()
    }, video_backend="torchcodec")
    episode_id = loader.episodes_metadata[episode]["episode_index"]
    # Private methods are intentional: this guide pins the loader's exact revision.
    # Decode only the requested frame instead of materializing a complete video.
    df = loader._load_parquet_data(episode_id)
    assert frame >= 0 and frame + 32 <= len(df), "Choose a complete 32-step window"
    videos = loader._load_video_data(episode_id, np.asarray([frame]))
    observation = {
        "video": {key: value[None] for key, value in videos.items()},
        "state": {key: np.asarray(df[f"state.{key}"].iloc[frame], dtype=np.float32)[None, None]
                  for key in ("arm_left", "arm_right")},
        "language": {"annotation.human.task_description": [[
            df["language.annotation.human.task_description"].iloc[frame]]]},
    }
    targets = np.concatenate([
        np.stack(df[f"action.{key}"].iloc[frame:frame + 32].tolist())
        for key in ("arm_left", "arm_right")], axis=-1).astype(np.float32)[None]
    assert targets.shape == (1, 32, 16) and np.isfinite(targets).all()
    for value in observation["video"].values():
        assert value.ndim == 5 and value.shape[:2] == (1, 1) and value.shape[-1] == 3
        assert value.dtype == np.uint8
    return observation, targets, len(loader)


def main(args):
    obs, targets, episodes = load_observation(args.dataset, args.episode, args.frame)
    report = {"dataset_episodes": episodes, "episode": args.episode, "frame": args.frame,
              "video_shapes": {k: list(v.shape) for k, v in obs["video"].items()},
              "data_only": args.data_only, "robot_connection": False}
    if not args.data_only:
        assert args.model, "--model is required for inference"
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        policy = Gr00tPolicy("new_embodiment", args.model, device="cuda:0")
        contract = policy.get_tt_rtc_model_contract()
        expected = {"enabled": True, "max_delay_steps": 6, "action_hz": 15.0,
                    "action_horizon": 32, "action_dimension": 16,
                    "model_action_horizon": 40, "model_action_dimension": 132,
                    "processor_action_horizon": 40, "processor_action_dimension": 132,
                    "num_inference_timesteps": 4, "num_timestep_buckets": 1000}
        assert contract == expected, contract
        report["model_contract"] = contract
        report["delays"] = []
        for delay in range(7):
            prefix = targets[:, :delay].copy()
            actions, _ = policy.get_action_tt_rtc(
                obs, committed_action_prefix=prefix, delay_steps=delay,
                action_horizon=32, temporal_overlap_steps=0)
            values = np.concatenate([actions[key] for key in ("arm_left", "arm_right")], axis=-1)
            assert values.shape == (1, 32, 16) and np.isfinite(values).all()
            assert np.array_equal(values[:, :delay], prefix)
            report["delays"].append({"delay": delay, "finite": True, "prefix_exact": True,
                "postfix_mse_physical_units": float(np.square(
                    values[:, delay:] - targets[:, delay:]).mean())})
        report["note"] = "One recorded observation; demonstration prefix, not closed-loop qualification"
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--report", required=True)
    parser.add_argument("--data-only", action="store_true")
    main(parser.parse_args())
