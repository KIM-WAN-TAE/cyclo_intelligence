#!/usr/bin/env python3
"""Create a source-preserving intervention-motion-trimmed dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml

from cyclo_data.converter.base_converter import ConversionConfig
from cyclo_data.converter.pipeline_worker import _convert_single_episode_worker
from cyclo_data.converter.to_lerobot_v21 import RosbagToLerobotConverter
from cyclo_data.reader.metadata_manager import MetadataManager


INTERVENTION_TOPIC = "/leader/intervention_mode"
ARM_ACTION_TOPICS = [
    "/command_source_arbiter/executed/arm_left",
    "/command_source_arbiter/executed/arm_right",
]


class InterventionAnalysisConverter(RosbagToLerobotConverter):
    """Analysis-only arm merger that drops isolated, unpaired command ticks."""

    pair_tolerance_sec = 0.050

    def __init__(self, config: ConversionConfig):
        super().__init__(config)
        self.last_action_pairing: dict[str, Any] = {}

    def _merge_action_messages(
        self,
        action_messages_by_topic: dict[str, list[tuple[float, np.ndarray]]],
        action_joint_names_by_topic: dict[str, list[str]],
    ) -> list[tuple[float, np.ndarray]]:
        if len(action_messages_by_topic) != 2:
            return super()._merge_action_messages(
                action_messages_by_topic,
                action_joint_names_by_topic,
            )
        missing = [
            topic
            for topic in self.config.action_topics
            if not action_messages_by_topic.get(topic)
        ]
        if missing:
            raise ValueError(
                "configured action topic(s) produced no data: "
                + ", ".join(sorted(missing))
            )

        topic_to_group = {
            topic: self._get_topic_group_key(topic, "action")
            for topic in action_messages_by_topic
        }
        topics = sorted(
            action_messages_by_topic,
            key=lambda topic: topic_to_group.get(topic, topic),
        )
        filters: dict[str, np.ndarray | None] = {}
        combined_names: list[str] = []
        for topic in topics:
            group = topic_to_group[topic]
            target_names = self._joint_order_by_group.get(group, [])
            message_names = action_joint_names_by_topic.get(topic, [])
            if target_names:
                indices = self._joint_order_index_array(message_names, target_names)
                if indices is None:
                    raise ValueError(f"cannot order action joints for {topic}")
                filters[topic] = indices
                combined_names.extend(target_names)
            else:
                filters[topic] = None
                combined_names.extend(message_names)
        self._action_joint_names = combined_names

        left = action_messages_by_topic[topics[0]]
        right = action_messages_by_topic[topics[1]]
        left_index = 0
        right_index = 0
        dropped_left = 0
        dropped_right = 0
        max_skew = 0.0
        paired: list[tuple[float, np.ndarray]] = []
        while left_index < len(left) and right_index < len(right):
            left_time, left_value = left[left_index]
            right_time, right_value = right[right_index]
            skew = float(left_time - right_time)
            if abs(skew) <= self.pair_tolerance_sec:
                left_filter = filters[topics[0]]
                right_filter = filters[topics[1]]
                if left_filter is not None:
                    left_value = left_value[left_filter]
                if right_filter is not None:
                    right_value = right_value[right_filter]
                paired.append((
                    max(left_time, right_time),
                    np.concatenate([left_value, right_value]).astype(
                        np.float32, copy=False
                    ),
                ))
                max_skew = max(max_skew, abs(skew))
                left_index += 1
                right_index += 1
            elif left_time < right_time:
                dropped_left += 1
                left_index += 1
            else:
                dropped_right += 1
                right_index += 1
        dropped_left += len(left) - left_index
        dropped_right += len(right) - right_index
        if not paired:
            raise ValueError("no paired arm commands remained")
        self.last_action_pairing = {
            "paired_commands": len(paired),
            "dropped_unpaired_left": dropped_left,
            "dropped_unpaired_right": dropped_right,
            "max_pair_skew_ms": max_skew * 1000.0,
            "pair_tolerance_ms": self.pair_tolerance_sec * 1000.0,
        }
        self._log_info(
            f"Merged {len(paired)} tolerant arm command pairs "
            f"(dropped left={dropped_left}, right={dropped_right})"
        )
        return paired


def _episode_is_complete(path: Path) -> bool:
    if not (path / "episode_info.json").is_file():
        return False
    if not (path / "metadata.yaml").is_file():
        return False
    if len(list(path.glob("*.mcap"))) < 1:
        return False
    videos = path / "videos"
    if len(list(videos.rglob("*.mp4"))) < 1:
        return False
    if len(list(videos.rglob("*_timestamps.parquet"))) < 1:
        return False
    try:
        info = json.loads((path / "episode_info.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        info.get("transcoding_status") == "done"
        and info.get("video_remux_status") == "done"
    )


def _episode_dirs(root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and path.name.isdigit() and _episode_is_complete(path)
        ),
        key=lambda path: int(path.name),
    )


def _digest_tree(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result[str(path.relative_to(root))] = digest.hexdigest()
    return result


def _digest_source_snapshot(
    root: Path,
    episodes: list[Path],
) -> dict[str, str]:
    selected_files = [path for path in root.iterdir() if path.is_file()]
    for episode in episodes:
        selected_files.extend(path for path in episode.rglob("*") if path.is_file())
    result: dict[str, str] = {}
    for path in sorted(selected_files):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result[str(path.relative_to(root))] = digest.hexdigest()
    return result


def _bag_timing(episode_dir: Path) -> tuple[float, float]:
    metadata = yaml.safe_load(
        (episode_dir / "metadata.yaml").read_text(encoding="utf-8")
    )
    info = metadata["rosbag2_bagfile_information"]
    start = float(info["starting_time"]["nanoseconds_since_epoch"]) / 1e9
    duration = float(info["duration"]["nanoseconds"]) / 1e9
    return start, duration


def _first_human_motion(
    episode: Any,
    *,
    delta_threshold: float,
) -> tuple[int, int, float]:
    if len(episode.action_sources) != int(episode.length):
        raise RuntimeError(
            f"episode {episode.episode_index}: intervention labels are incomplete"
        )
    human_index = next(
        (index for index, source in enumerate(episode.action_sources) if source == "human"),
        None,
    )
    if human_index is None:
        raise RuntimeError(
            f"episode {episode.episode_index}: no intervention=true frame"
        )

    actions = np.stack(episode.action).astype(np.float64, copy=False)
    for index in range(max(1, human_index + 1), len(actions)):
        delta = float(np.max(np.abs(actions[index] - actions[index - 1])))
        if not np.isfinite(delta) or delta > float(delta_threshold):
            return human_index, index, delta
    raise RuntimeError(
        f"episode {episode.episode_index}: no arm motion after intervention"
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _video_frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nk=1:nw=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--robot-config", required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--delta-threshold", type=float, default=5e-4)
    parser.add_argument(
        "--episode-start",
        type=int,
        help="only curate complete episodes whose numeric index is at least this value",
    )
    parser.add_argument("--curate-only", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    curated = args.curated.resolve()
    output = args.output.resolve() if args.output is not None else None
    stage = args.stage.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if curated.exists():
        raise FileExistsError(curated)
    if not args.curate_only and output is None:
        raise ValueError("--output is required unless --curate-only is set")
    if output is not None and output.exists():
        raise FileExistsError(output)

    source_episodes = _episode_dirs(source)
    if args.episode_start is not None:
        source_episodes = [
            path for path in source_episodes
            if int(path.name) >= args.episode_start
        ]
    if not source_episodes:
        raise RuntimeError(f"no numeric episode directories: {source}")

    selected_indices = {int(path.name) for path in source_episodes}
    ignored_numeric_dirs = sorted(
        int(path.name)
        for path in source.iterdir()
        if path.is_dir() and path.name.isdigit() and int(path.name) not in selected_indices
    )
    source_before = _digest_source_snapshot(source, source_episodes)
    analysis_config = ConversionConfig(
        repo_id="local/intervention-motion-analysis",
        output_dir=(output.parent if output is not None else curated.parent)
        / ".intervention_motion_analysis_unused",
        fps=args.fps,
        robot_type="f2",
        robot_config_path=args.robot_config,
        selected_action_topics=list(ARM_ACTION_TOPICS),
        use_videos=False,
        apply_trim=False,
        apply_exclude_regions=False,
        trim_stationary_edges=False,
    )
    analysis_converter = InterventionAnalysisConverter(analysis_config)

    analysis_stage = stage.parent / f".{stage.name}_analysis"
    reports: list[dict[str, Any]] = []
    for output_index, episode_dir in enumerate(source_episodes):
        staged_episode = analysis_stage / f"{episode_dir.name}_converted"
        _, success, _ = _convert_single_episode_worker(
            str(episode_dir),
            str(staged_episode),
            args.fps,
            False,
            True,
        )
        if not success:
            raise RuntimeError(f"stage1 analysis failed: {episode_dir}")
        episode = analysis_converter.convert_single_rosbag(
            staged_episode,
            output_index,
        )
        if episode is None:
            raise RuntimeError(f"analysis conversion failed: {episode_dir}")
        human_index, motion_index, motion_delta = _first_human_motion(
            episode,
            delta_threshold=args.delta_threshold,
        )
        bag_start, bag_duration = _bag_timing(episode_dir)
        intervention_abs = float(episode.grid_log_times_sec[human_index])
        motion_abs = float(episode.grid_log_times_sec[motion_index])
        intervention_relative = intervention_abs - bag_start
        motion_relative = motion_abs - bag_start
        reports.append(
            {
                "source_episode_index": int(episode_dir.name),
                "output_episode_index": output_index,
                "source_duration_sec": bag_duration,
                "source_frames_at_target_fps": int(episode.length),
                "intervention_frame": human_index,
                "intervention_on_sec": intervention_relative,
                "first_motion_frame": motion_index,
                "first_motion_sec": motion_relative,
                "stationary_after_intervention_sec": motion_abs - intervention_abs,
                "first_motion_delta_rad": motion_delta,
                "trim_start_time": motion_abs,
                "trim_start_sec": motion_relative,
                "trim_start_frame_at_target_fps": int(round(motion_relative * args.fps)),
                "expected_first_action": np.asarray(
                    episode.action[motion_index], dtype=np.float32
                ).tolist(),
                "action_pairing": dict(analysis_converter.last_action_pairing),
            }
        )

    curated.mkdir(parents=True)
    for source_file in source.iterdir():
        if source_file.is_file():
            shutil.copy2(source_file, curated / source_file.name)
    for episode_dir in source_episodes:
        shutil.copytree(
            episode_dir,
            curated / episode_dir.name,
            copy_function=shutil.copy2,
        )
    metadata_manager = MetadataManager()
    for report in reports:
        episode_dir = curated / str(report["source_episode_index"])
        _, duration = _bag_timing(episode_dir)
        bag_start, _ = _bag_timing(episode_dir)
        config = {
            "trim_points": {
                "start": {
                    "frame": report["trim_start_frame_at_target_fps"],
                    "time": report["trim_start_time"],
                    "relative_time": report["trim_start_sec"],
                },
                "end": {
                    "frame": int(round(duration * args.fps)),
                    "time": bag_start + duration,
                    "relative_time": duration,
                },
            },
            "curation": {
                "format": "cyclo.intervention_motion_trim/v1",
                "source_episode_index": report["source_episode_index"],
                "target_fps": args.fps,
                "command_delta_threshold_rad": args.delta_threshold,
                "interval": (
                    "first meaningful arm command motion after "
                    "intervention=true through episode end"
                ),
                "intervention_topic": INTERVENTION_TOPIC,
                "action_topics": list(ARM_ACTION_TOPICS),
            },
        }
        if not metadata_manager.save_robot_config(episode_dir, config):
            raise RuntimeError(f"failed to save trim metadata: {episode_dir}")

    manifest = {
        "format": "cyclo.intervention_motion_curation/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "curated_rosbag": str(curated),
        "lerobot_output": str(output) if output is not None else None,
        "source_untouched": True,
        "selected_complete_episode_indices": sorted(selected_indices),
        "ignored_incomplete_episode_indices": ignored_numeric_dirs,
        "trim_rule": {
            "intervention_topic": INTERVENTION_TOPIC,
            "action_topics": list(ARM_ACTION_TOPICS),
            "target_fps": args.fps,
            "meaningful_command_delta_threshold_rad": args.delta_threshold,
            "start": "first meaningful arm motion after intervention=true",
            "end": "episode end",
        },
        "episodes": reports,
    }
    _write_json(curated / "curation_manifest.json", manifest)

    if args.curate_only:
        source_after = _digest_source_snapshot(source, source_episodes)
        if source_before != source_after:
            raise RuntimeError("source rosbag dataset changed during curation")
        curated_source_hashes = {
            relative: digest
            for relative, digest in _digest_tree(curated).items()
            if relative in source_before
        }
        if curated_source_hashes != source_before:
            raise RuntimeError("curated rosbag copy does not preserve source files")
        validation_report = {
            "status": "passed",
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "format": "rosbag2 metadata curation",
            "episodes": len(reports),
            "source_sha256_unchanged": True,
            "curated_rosbag_source_files_match": True,
            "mcap_rewritten": False,
            "videos_regenerated": False,
            "trim_rule": manifest["trim_rule"],
            "per_episode": reports,
        }
        _write_json(curated / "validation_report.json", validation_report)
        print(json.dumps(validation_report, sort_keys=True))
        return 0

    assert output is not None

    staged_paths: list[Path] = []
    for episode_dir in _episode_dirs(curated):
        staged_episode = stage / f"{episode_dir.name}_converted"
        _, success, _ = _convert_single_episode_worker(
            str(episode_dir),
            str(staged_episode),
            args.fps,
            False,
            True,
        )
        if not success:
            raise RuntimeError(f"stage1 conversion failed: {episode_dir}")
        staged_paths.append(staged_episode)

    conversion_config = ConversionConfig(
        repo_id=f"local/{output.name}",
        output_dir=output,
        fps=args.fps,
        robot_type="f2",
        robot_config_path=args.robot_config,
        selected_action_topics=list(ARM_ACTION_TOPICS),
        trim_stationary_edges=False,
        source_rosbags=[str(path) for path in _episode_dirs(curated)],
    )
    converter = RosbagToLerobotConverter(conversion_config)
    if not converter.convert_multiple_rosbags(staged_paths):
        raise RuntimeError("LeRobot v2.1 conversion failed")

    if (source / "README.md").is_file():
        shutil.copy2(source / "README.md", output / "README.md")
    manifest["lerobot_output"] = str(output)
    _write_json(output / "meta" / "curation_manifest.json", manifest)

    root_info_path = output / "info.json"
    root_info = json.loads(root_info_path.read_text(encoding="utf-8"))
    root_info.setdefault("conversion_config", {})[
        "intervention_motion_trim"
    ] = manifest["trim_rule"]
    _write_json(root_info_path, root_info)

    meta_info = json.loads((output / "meta" / "info.json").read_text(encoding="utf-8"))
    parquet_paths = sorted((output / "data").rglob("*.parquet"))
    if len(parquet_paths) != len(reports):
        raise RuntimeError(
            f"parquet episode count mismatch: {len(parquet_paths)} != {len(reports)}"
        )

    validation_episodes: list[dict[str, Any]] = []
    total_frames = 0
    for report, parquet_path in zip(reports, parquet_paths):
        table = pq.read_table(parquet_path)
        frame_count = int(table.num_rows)
        total_frames += frame_count
        if frame_count <= 0:
            raise RuntimeError(f"empty output episode: {parquet_path}")
        action_source = table["action_source"].to_pylist()
        if action_source[0] != "human":
            raise RuntimeError(
                f"episode {report['output_episode_index']} does not start in human mode"
            )
        first_action = np.asarray(table["action"][0].as_py(), dtype=np.float32)
        if not np.allclose(
            first_action,
            np.asarray(report["expected_first_action"], dtype=np.float32),
            rtol=0.0,
            atol=1e-6,
        ):
            raise RuntimeError(
                f"episode {report['output_episode_index']} starts at the wrong action"
            )
        videos = sorted(
            output.glob(
                "videos/chunk-*/observation.images.rgb.*/"
                f"episode_{report['output_episode_index']:06d}.mp4"
            )
        )
        if len(videos) != 3:
            raise RuntimeError(
                f"episode {report['output_episode_index']} video count: {len(videos)}"
            )
        video_frames = {
            str(path.relative_to(output)): _video_frame_count(path) for path in videos
        }
        if set(video_frames.values()) != {frame_count}:
            raise RuntimeError(
                f"episode {report['output_episode_index']} video/parquet mismatch"
            )
        validation_episodes.append(
            {
                "episode_index": report["output_episode_index"],
                "source_episode_index": report["source_episode_index"],
                "frames": frame_count,
                "starts_in_human_mode": True,
                "first_action_matches_detected_motion": True,
                "videos": video_frames,
            }
        )

    source_after = _digest_source_snapshot(source, source_episodes)
    if source_before != source_after:
        raise RuntimeError("source rosbag dataset changed during curation")
    curated_source_hashes = {
        relative: digest
        for relative, digest in _digest_tree(curated).items()
        if relative in source_before
    }
    if curated_source_hashes != source_before:
        raise RuntimeError("curated rosbag copy does not preserve source files")

    validation_report = {
        "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "format": "LeRobot v2.1",
        "fps": args.fps,
        "episodes": len(reports),
        "frames": total_frames,
        "videos": len(reports) * 3,
        "state_dim": meta_info["features"]["observation.state"]["shape"][0],
        "action_dim": meta_info["features"]["action"]["shape"][0],
        "source_sha256_unchanged": True,
        "curated_rosbag_source_files_match": True,
        "all_episodes_start_at_detected_human_motion": True,
        "video_frame_counts_match_parquet": True,
        "per_episode": validation_episodes,
    }
    _write_json(output / "validation_report.json", validation_report)
    print(json.dumps(validation_report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
