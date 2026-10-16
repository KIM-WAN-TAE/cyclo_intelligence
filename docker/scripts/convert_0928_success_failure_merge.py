#!/usr/bin/env python3
"""Merge selected success/failure recordings and convert to LeRobot v2.1."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cyclo_data.converter.base_converter import ConversionConfig
from cyclo_data.converter.pipeline_worker import _convert_single_episode_worker

from curate_intervention_motion_dataset import InterventionAnalysisConverter


ARM_ACTION_TOPICS = [
    "/command_source_arbiter/executed/arm_left",
    "/command_source_arbiter/executed/arm_right",
]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def source_snapshot(paths: list[Path]) -> dict[str, tuple[int, int]]:
    """Cheap mutation guard: relative file path -> (size, mtime_ns)."""
    snapshot: dict[str, tuple[int, int]] = {}
    for episode in paths:
        for path in sorted(item for item in episode.rglob("*") if item.is_file()):
            stat = path.stat()
            snapshot[str(path)] = (int(stat.st_size), int(stat.st_mtime_ns))
    return snapshot


def validate_source_episode(
    episode: Path,
    *,
    expected_success: bool,
) -> dict[str, Any]:
    if not episode.is_dir():
        raise FileNotFoundError(episode)
    info_path = episode / "episode_info.json"
    if not info_path.is_file():
        raise RuntimeError(f"missing episode_info.json: {episode}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    actual_success = info.get("episode_success")
    if actual_success is not expected_success:
        raise RuntimeError(
            f"{episode}: episode_success={actual_success!r}, "
            f"expected {expected_success!r}"
        )
    if info.get("transcoding_status") != "done":
        raise RuntimeError(f"{episode}: transcoding_status is not done")
    if info.get("video_remux_status") != "done":
        raise RuntimeError(f"{episode}: video_remux_status is not done")

    mcaps = sorted(episode.glob("*.mcap"))
    mp4s = sorted((episode / "videos").rglob("*.mp4"))
    sidecars = sorted((episode / "videos").rglob("*_timestamps.parquet"))
    if len(mcaps) != 1 or len(mp4s) != 3 or len(sidecars) != 3:
        raise RuntimeError(
            f"{episode}: expected 1 MCAP/3 MP4/3 sidecars, got "
            f"{len(mcaps)}/{len(mp4s)}/{len(sidecars)}"
        )
    return {
        "episode_success": actual_success,
        "transcoding_status": info["transcoding_status"],
        "video_remux_status": info["video_remux_status"],
        "mcap_files": len(mcaps),
        "video_files": len(mp4s),
        "timestamp_sidecars": len(sidecars),
    }


def video_frame_count(path: Path) -> int:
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
    parser.add_argument("--success-root", type=Path, required=True)
    parser.add_argument("--failure-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--reuse-stage", action="store_true")
    args = parser.parse_args()

    success_root = args.success_root.resolve()
    failure_root = args.failure_root.resolve()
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
    for group, root, episode_range, expected_success in [
        ("success", success_root, range(11, 26), True),
        ("failure", failure_root, range(26, 41), False),
    ]:
        for source_index in episode_range:
            episode = root / str(source_index)
            checks = validate_source_episode(
                episode,
                expected_success=expected_success,
            )
            source_paths.append(episode)
            selections.append(
                {
                    "output_episode_index": len(selections),
                    "group": group,
                    "source_dataset": str(root),
                    "source_episode_index": source_index,
                    "source_episode_path": str(episode),
                    "expected_episode_success": expected_success,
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
    # Some recordings contain isolated left/right command publishes. The
    # curation converter pairs both arms within 50 ms and drops only unmatched
    # ticks, instead of silently omitting the entire episode.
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
    if len(episodes_data) != len(staged_paths):
        raise RuntimeError("not every selected source produced an episode")
    episodes_data.sort(key=lambda episode: episode.episode_index)
    converter._direct_v21_video_output = bool(direct_video_output)
    if direct_video_output:
        converter._attach_direct_video_sources(episodes_data)
    if not converter.write_from_episodes(episodes_data):
        raise RuntimeError("LeRobot v2.1 conversion failed")
    converter._cleanup_output_temp_dirs()
    converter._cleanup_source_synced_cache(staged_paths)

    for root in (success_root, failure_root):
        readme = root / "README.md"
        if readme.is_file():
            shutil.copy2(readme, output / "README.md")
            break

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
        episode_indices = set(table["episode_index"].to_pylist())
        if episode_indices != {output_index}:
            raise RuntimeError(
                f"{parquet_path}: episode indices {episode_indices} != {output_index}"
            )
        expected_success = bool(selection["expected_episode_success"])
        success_values = set(table["episode_success"].to_pylist())
        if success_values != {expected_success}:
            raise RuntimeError(
                f"{parquet_path}: episode_success {success_values} != "
                f"{expected_success}"
            )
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

    after = source_snapshot(source_paths)
    if before != after:
        raise RuntimeError("one or more source files changed during conversion")

    manifest = {
        "format": "cyclo.success_failure_merge/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "lerobot_version": "v2.1",
        "fps": args.fps,
        "robot_type": "f2",
        "arm_command_pairing": {
            "strategy": "nearest paired left/right publishes",
            "tolerance_ms": 50.0,
            "unmatched_ticks": "dropped",
        },
        "composition": {
            "output_episode_range": [0, 29],
            "success": {
                "source_dataset": str(success_root),
                "source_episode_range": [11, 25],
                "output_episode_range": [0, 14],
                "count": 15,
            },
            "failure": {
                "source_dataset": str(failure_root),
                "source_episode_range": [26, 40],
                "output_episode_range": [15, 29],
                "count": 15,
            },
        },
        "source_datasets_unchanged": True,
        "episodes": selections,
    }
    write_json(output / "meta" / "merge_manifest.json", manifest)

    root_info_path = output / "info.json"
    root_info = json.loads(root_info_path.read_text(encoding="utf-8"))
    root_info["composition"] = manifest["composition"]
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
        "successful_episodes": 15,
        "failed_episodes": 15,
        "frames": total_frames,
        "videos": expected_videos,
        "state_dim": features["observation.state"]["shape"][0],
        "action_dim": features["action"]["shape"][0],
        "episode_success_feature": True,
        "video_frame_counts_match_parquet": True,
        "source_datasets_unchanged": True,
        "per_episode": validation_episodes,
    }
    write_json(output / "validation_report.json", validation)
    print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
