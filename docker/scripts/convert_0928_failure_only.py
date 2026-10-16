#!/usr/bin/env python3
"""Convert the failed 0928 inference episodes to a standalone LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from convert_0928_success_failure_merge import (
    ARM_ACTION_TOPICS,
    ConversionConfig,
    InterventionAnalysisConverter,
    _convert_single_episode_worker,
    source_snapshot,
    validate_source_episode,
    video_frame_count,
    write_json,
)


SOURCE_EPISODE_INDICES = range(26, 41)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--reuse-stage", action="store_true")
    args = parser.parse_args()

    source_root = args.source.resolve()
    output = args.output.resolve()
    stage = args.stage.resolve()
    robot_config = args.robot_config.resolve()
    if output.exists():
        raise FileExistsError(output)
    if stage.exists() and not args.reuse_stage:
        raise FileExistsError(stage)
    if not robot_config.is_file():
        raise FileNotFoundError(robot_config)

    selections: list[dict[str, Any]] = []
    source_paths: list[Path] = []
    for output_index, source_index in enumerate(SOURCE_EPISODE_INDICES):
        source = source_root / str(source_index)
        checks = validate_source_episode(source, expected_success=False)
        source_paths.append(source)
        selections.append(
            {
                "output_episode_index": output_index,
                "source_dataset": str(source_root),
                "source_episode_index": source_index,
                "source_episode_path": str(source),
                "expected_episode_success": False,
                "source_checks": checks,
            }
        )

    before = source_snapshot(source_paths)
    stage.mkdir(parents=True, exist_ok=args.reuse_stage)
    staged_paths: list[Path] = []
    for selection, source in zip(selections, source_paths):
        staged = stage / f"episode_{selection['output_episode_index']:06d}_converted"
        if args.reuse_stage:
            if not staged.is_dir():
                raise RuntimeError(f"missing reusable staged episode: {staged}")
        else:
            _, success, _ = _convert_single_episode_worker(
                str(source),
                str(staged),
                args.fps,
                False,
                True,
            )
            if not success:
                raise RuntimeError(f"Stage 1 conversion failed: {source}")
        staged_paths.append(staged)

    config = ConversionConfig(
        repo_id=f"local/{output.name}",
        output_dir=output,
        fps=args.fps,
        robot_type="f2",
        robot_config_path=str(robot_config),
        selected_action_topics=list(ARM_ACTION_TOPICS),
        trim_stationary_edges=False,
        source_rosbags=[str(path) for path in source_paths],
    )
    converter = InterventionAnalysisConverter(config)
    direct_video_output = converter._can_use_direct_video_output(staged_paths)
    original_use_videos = bool(converter.config.use_videos)
    if direct_video_output:
        converter.config.use_videos = False
    episodes_data = []
    try:
        for output_index, staged_path in enumerate(staged_paths):
            episode = converter.convert_single_rosbag(staged_path, output_index)
            if episode is None:
                raise RuntimeError(f"failed to parse output episode {output_index}")
            episodes_data.append(episode)
            pairing = dict(converter.last_action_pairing)
            if pairing:
                selections[output_index]["arm_action_pairing"] = pairing
    finally:
        converter.config.use_videos = original_use_videos

    episodes_data.sort(key=lambda episode: episode.episode_index)
    converter._direct_v21_video_output = bool(direct_video_output)
    if direct_video_output:
        converter._attach_direct_video_sources(episodes_data)
    if not converter.write_from_episodes(episodes_data):
        raise RuntimeError("LeRobot v2.1 conversion failed")
    converter._cleanup_output_temp_dirs()
    converter._cleanup_source_synced_cache(staged_paths)

    readme = source_root / "README.md"
    if readme.is_file():
        shutil.copy2(readme, output / "README.md")

    parquet_paths = sorted((output / "data").rglob("*.parquet"))
    if len(parquet_paths) != len(selections):
        raise RuntimeError(
            f"output parquet count {len(parquet_paths)} != {len(selections)}"
        )

    total_frames = 0
    validation_episodes: list[dict[str, Any]] = []
    for selection, parquet_path in zip(selections, parquet_paths):
        output_index = int(selection["output_episode_index"])
        table = pq.read_table(parquet_path)
        frame_count = int(table.num_rows)
        if frame_count <= 0:
            raise RuntimeError(f"empty episode parquet: {parquet_path}")
        required = {
            "episode_index",
            "timestamp",
            "observation.state",
            "action",
            "episode_success",
        }
        missing = required - set(table.column_names)
        if missing:
            raise RuntimeError(f"{parquet_path}: missing columns {sorted(missing)}")
        if set(table["episode_index"].to_pylist()) != {output_index}:
            raise RuntimeError(f"{parquet_path}: episode index mismatch")
        if set(table["episode_success"].to_pylist()) != {False}:
            raise RuntimeError(f"{parquet_path}: contains a non-failure row")

        videos = sorted(
            output.glob(
                "videos/chunk-*/observation.images.rgb.*/"
                f"episode_{output_index:06d}.mp4"
            )
        )
        if len(videos) != 3:
            raise RuntimeError(
                f"episode {output_index}: expected 3 videos, got {len(videos)}"
            )
        video_frames = {
            str(path.relative_to(output)): video_frame_count(path) for path in videos
        }
        if set(video_frames.values()) != {frame_count}:
            raise RuntimeError(
                f"episode {output_index}: video/parquet frames differ: "
                f"{video_frames} vs {frame_count}"
            )
        total_frames += frame_count
        validation_episodes.append(
            {
                **selection,
                "output_frames": frame_count,
                "episode_index_matches_output": True,
                "episode_success_preserved": True,
                "video_frames": video_frames,
                "video_frames_match_parquet": True,
            }
        )

    meta_info_path = output / "meta" / "info.json"
    meta_info = json.loads(meta_info_path.read_text(encoding="utf-8"))
    expected_videos = len(selections) * 3
    if int(meta_info.get("total_episodes", -1)) != len(selections):
        raise RuntimeError("meta/info.json total_episodes mismatch")
    if int(meta_info.get("total_frames", -1)) != total_frames:
        raise RuntimeError("meta/info.json total_frames mismatch")
    if int(meta_info.get("total_videos", -1)) != expected_videos:
        raise RuntimeError("meta/info.json total_videos mismatch")
    if int(meta_info.get("fps", -1)) != args.fps:
        raise RuntimeError("meta/info.json fps mismatch")
    features = meta_info.get("features", {})
    if features.get("episode_success", {}).get("dtype") != "bool":
        raise RuntimeError("episode_success bool feature missing")

    if before != source_snapshot(source_paths):
        raise RuntimeError("one or more source files changed during conversion")

    manifest = {
        "format": "cyclo.failure_only/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "lerobot_version": "v2.1",
        "fps": args.fps,
        "robot_type": "f2",
        "arm_command_pairing": {
            "strategy": "nearest paired left/right publishes",
            "tolerance_ms": 50.0,
            "unmatched_ticks": "dropped",
        },
        "source_dataset": str(source_root),
        "source_episode_range": [26, 40],
        "output_episode_range": [0, 14],
        "failed_episode_count": len(selections),
        "source_dataset_unchanged": True,
        "episodes": selections,
    }
    write_json(output / "meta" / "failure_selection_manifest.json", manifest)

    root_info_path = output / "info.json"
    root_info = json.loads(root_info_path.read_text(encoding="utf-8"))
    root_info["composition"] = {
        "failure": {
            "source_dataset": str(source_root),
            "source_episode_range": [26, 40],
            "output_episode_range": [0, 14],
            "count": len(selections),
        }
    }
    root_info["total_episodes"] = len(selections)
    root_info["total_frames"] = total_frames
    root_info["total_videos"] = expected_videos
    root_info["splits"] = {"train": f"0:{len(selections)}"}
    write_json(root_info_path, root_info)

    validation = {
        "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "format": "LeRobot v2.1",
        "fps": args.fps,
        "episodes": len(selections),
        "successful_episodes": 0,
        "failed_episodes": len(selections),
        "frames": total_frames,
        "videos": expected_videos,
        "state_dim": features["observation.state"]["shape"][0],
        "action_dim": features["action"]["shape"][0],
        "episode_success_feature": True,
        "video_frame_counts_match_parquet": True,
        "source_dataset_unchanged": True,
        "per_episode": validation_episodes,
    }
    write_json(output / "validation_report.json", validation)
    print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
