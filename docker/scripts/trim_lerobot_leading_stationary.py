#!/usr/bin/env python3
"""Trim leading stationary action frames from selected LeRobot v2.1 episodes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


STD_FLOOR = 1e-3


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def replace_column(table: pa.Table, name: str, values: pa.Array) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise KeyError(name)
    return table.set_column(index, table.schema.field(index), values)


def vector_stats(values: np.ndarray, count: int) -> dict[str, Any]:
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.maximum(np.std(values, axis=0), STD_FLOOR).tolist(),
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "count": [count],
    }


def scalar_stats(values: np.ndarray, count: int) -> dict[str, Any]:
    return {
        "min": [values.min().item()],
        "max": [values.max().item()],
        "mean": [float(values.mean())],
        "std": [float(values.std())],
        "count": [count],
    }


def video_stats(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    positions = np.linspace(0, total - 1, min(8, total), dtype=int)
    samples = []
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"cannot decode frame {position}: {path}")
        samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    frames = np.asarray(samples, dtype=np.float32) / 255.0
    channels = [frames[:, :, :, channel] for channel in range(3)]
    return {
        "min": [[[float(channel.min())]] for channel in channels],
        "max": [[[float(channel.max())]] for channel in channels],
        "mean": [[[float(channel.mean())]] for channel in channels],
        "std": [[[float(channel.std())]] for channel in channels],
        "count": [len(samples)],
    }


def probe_frames(path: Path) -> int:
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


def trim_video(source: Path, destination: Path, start_frame: int, fps: int) -> None:
    temporary = destination.with_name(f".{destination.stem}.prefix-trim.mp4")
    temporary.unlink(missing_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-an",
            "-vf",
            f"trim=start_frame={start_frame},setpts=N/({fps}*TB)",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temporary),
        ],
        check=True,
    )
    os.replace(temporary, destination)


def shift_annotation(annotation: dict[str, Any], prefix: int, new_length: int) -> None:
    annotation["meta_data"]["task_duration"] = new_length
    annotation["meta_data"]["valid_duration"] = [0, new_length]
    for key in ("skill_annotation", "sub_task_annotation"):
        transformed = []
        for row in annotation.get(key, []):
            start, end = map(int, row["frame_duration"])
            start = max(0, start - prefix)
            end = max(0, end - prefix)
            if end <= start:
                continue
            item = dict(row)
            item["frame_duration"] = [start, min(end, new_length)]
            transformed.append(item)
        if key in annotation:
            annotation[key] = transformed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--motion-threshold-rad", type=float, default=5e-4)
    parser.add_argument("--min-prefix-frames", type=int, default=15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    work = args.work.resolve()
    backup = args.backup.resolve()
    targets = sorted(set(args.episodes))
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    if work.exists() or backup.exists():
        raise FileExistsError(f"work or backup already exists: {work}, {backup}")
    if args.motion_threshold_rad <= 0 or args.min_prefix_frames <= 0:
        raise ValueError("threshold and min-prefix-frames must be positive")

    info = load_json(dataset / "meta/info.json")
    fps = int(info["fps"])
    total_episodes = int(info["total_episodes"])
    if any(ep < 0 or ep >= total_episodes for ep in targets):
        raise ValueError(f"target episodes outside 0..{total_episodes - 1}")

    parquet_paths = sorted((dataset / "data").rglob("episode_*.parquet"))
    if len(parquet_paths) != total_episodes:
        raise RuntimeError("parquet episode count does not match meta/info.json")
    source_tables: dict[int, pa.Table] = {}
    prefixes: dict[int, int] = {}
    for path in parquet_paths:
        episode = int(path.stem.rsplit("_", 1)[1])
        table = pq.read_table(path)
        source_tables[episode] = table
        if episode not in targets:
            continue
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        deltas = np.max(np.abs(np.diff(actions, axis=0)), axis=1)
        moving = np.flatnonzero(deltas > args.motion_threshold_rad)
        if moving.size == 0:
            raise RuntimeError(f"episode {episode}: no meaningful action motion")
        prefix = int(moving[0] + 1)
        if prefix < args.min_prefix_frames:
            raise RuntimeError(
                f"episode {episode}: leading stationary prefix too short: {prefix}"
            )
        prefixes[episode] = prefix

    shutil.copytree(dataset, work, copy_function=shutil.copy2)
    tables: dict[int, pa.Table] = {}
    lengths: dict[int, int] = {}
    global_index = 0
    for episode in range(total_episodes):
        table = source_tables[episode]
        prefix = prefixes.get(episode, 0)
        if prefix:
            table = table.slice(prefix)
            table = replace_column(
                table,
                "timestamp",
                pa.array(
                    np.arange(table.num_rows, dtype=np.float64) / fps,
                    type=pa.float64(),
                ),
            )
        table = replace_column(
            table,
            "index",
            pa.array(
                range(global_index, global_index + table.num_rows),
                type=pa.int64(),
            ),
        )
        destination = work / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        temporary = destination.with_name(f".{destination.name}.tmp")
        pq.write_table(table, temporary, compression="snappy", version="2.6")
        os.replace(temporary, destination)
        tables[episode] = table
        lengths[episode] = int(table.num_rows)
        global_index += table.num_rows

    camera_dirs = sorted((dataset / "videos").glob("chunk-*/*"))
    camera_names = [path.name for path in camera_dirs if path.is_dir()]
    if len(camera_names) != 3:
        raise RuntimeError(f"expected 3 camera directories, got {camera_names}")
    for episode, prefix in prefixes.items():
        for camera_dir in camera_dirs:
            source_video = camera_dir / f"episode_{episode:06d}.mp4"
            destination = work / source_video.relative_to(dataset)
            trim_video(source_video, destination, prefix, fps)
            if probe_frames(destination) != lengths[episode]:
                raise RuntimeError(f"video length mismatch: {destination}")

        annotation_path = work / f"annotations/chunk-{episode // 1000:03d}/episode_{episode:06d}.json"
        annotation = load_json(annotation_path)
        shift_annotation(annotation, prefix, lengths[episode])
        write_json(annotation_path, annotation, indent=4)

    episodes_path = work / "meta/episodes.jsonl"
    episode_rows = [json.loads(line) for line in episodes_path.read_text().splitlines() if line]
    for row in episode_rows:
        row["length"] = lengths[int(row["episode_index"])]
    episodes_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episode_rows),
        encoding="utf-8",
    )

    reuse_path = work / "meta/frame_reuse.parquet"
    if reuse_path.is_file():
        reuse = pq.read_table(reuse_path)
        rows = []
        for row in reuse.to_pylist():
            episode = int(row["episode_index"])
            target = int(row["target_frame_index"])
            prefix = prefixes.get(episode, 0)
            if target < prefix:
                continue
            row["target_frame_index"] = target - prefix
            rows.append(row)
        replacement = pa.Table.from_pylist(rows, schema=reuse.schema)
        temporary = reuse_path.with_name(f".{reuse_path.name}.tmp")
        pq.write_table(replacement, temporary, compression="snappy", version="2.6")
        os.replace(temporary, reuse_path)

    stats_path = work / "meta/episodes_stats.jsonl"
    stats_rows = [json.loads(line) for line in stats_path.read_text().splitlines() if line]
    global_start = 0
    for row in stats_rows:
        episode = int(row["episode_index"])
        table = tables[episode]
        count = int(table.num_rows)
        stats = row["stats"]
        stats["index"] = scalar_stats(
            np.arange(global_start, global_start + count, dtype=np.int64), count
        )
        if episode in prefixes:
            stats["observation.state"] = vector_stats(
                np.asarray(table["observation.state"].to_pylist(), dtype=np.float32),
                count,
            )
            stats["action"] = vector_stats(
                np.asarray(table["action"].to_pylist(), dtype=np.float32), count
            )
            stats["timestamp"] = scalar_stats(
                np.asarray(table["timestamp"].to_pylist(), dtype=np.float64), count
            )
            stats["frame_index"] = scalar_stats(np.arange(count, dtype=np.int64), count)
            for name in ("episode_index", "task_index", "episode_success", "subtask_index"):
                if name in stats and name in table.column_names:
                    stats[name] = scalar_stats(np.asarray(table[name].to_pylist()), count)
            for camera_name in camera_names:
                video = work / (
                    f"videos/chunk-{episode // 1000:03d}/{camera_name}/"
                    f"episode_{episode:06d}.mp4"
                )
                stats[camera_name] = video_stats(video)
        global_start += count
    stats_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in stats_rows),
        encoding="utf-8",
    )

    total_frames = sum(lengths.values())
    info["total_frames"] = total_frames
    write_json(work / "meta/info.json", info, indent=4)
    root_info_path = work / "info.json"
    root_info = load_json(root_info_path)
    root_info["total_frames"] = total_frames
    root_info.setdefault("conversion_config", {})["leading_stationary_trim"] = {
        "episodes": targets,
        "motion_threshold_rad": args.motion_threshold_rad,
        "rule": "remove frames before the first meaningful arm/gripper action change",
    }
    write_json(root_info_path, root_info)

    trim_rows = [
        {
            "episode_index": episode,
            "source_episode_index": 11 + episode,
            "original_frames": int(source_tables[episode].num_rows),
            "removed_leading_frames": prefixes[episode],
            "removed_leading_seconds": prefixes[episode] / fps,
            "filtered_frames": lengths[episode],
        }
        for episode in targets
    ]
    report = {
        "status": "passed",
        "format": "cyclo.lerobot_leading_stationary_trim/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "fps": fps,
        "motion_threshold_rad": args.motion_threshold_rad,
        "original_total_frames": sum(int(table.num_rows) for table in source_tables.values()),
        "removed_total_frames": sum(prefixes.values()),
        "filtered_total_frames": total_frames,
        "episodes": trim_rows,
    }
    write_json(work / "meta/leading_stationary_trim_report.json", report)

    manifest_path = work / "meta/merge_manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        manifest.setdefault("postprocessing", []).append(report)
        write_json(manifest_path, manifest)

    expected_global = 0
    validation_episodes = []
    for episode in range(total_episodes):
        table = pq.read_table(
            work / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        )
        count = int(table.num_rows)
        if table["index"].to_pylist() != list(range(expected_global, expected_global + count)):
            raise RuntimeError(f"episode {episode}: global index mismatch")
        if set(table["episode_index"].to_pylist()) != {episode}:
            raise RuntimeError(f"episode {episode}: episode_index mismatch")
        timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        if len(timestamps) > 1 and not np.allclose(
            np.diff(timestamps), 1.0 / fps, rtol=0.0, atol=1e-6
        ):
            raise RuntimeError(f"episode {episode}: timestamp grid mismatch")
        videos = sorted(
            work.glob(
                f"videos/chunk-{episode // 1000:03d}/*/episode_{episode:06d}.mp4"
            )
        )
        video_frames = {str(path.relative_to(work)): probe_frames(path) for path in videos}
        if len(videos) != 3 or set(video_frames.values()) != {count}:
            raise RuntimeError(f"episode {episode}: video/parquet mismatch")
        success_values = set(table["episode_success"].to_pylist())
        expected_success = episode < 15
        if success_values != {expected_success}:
            raise RuntimeError(f"episode {episode}: episode_success mismatch")
        validation_episodes.append(
            {
                "episode_index": episode,
                "frames": count,
                "episode_success": expected_success,
                "videos": video_frames,
            }
        )
        expected_global += count

    validation = {
        "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "format": "LeRobot v2.1",
        "fps": fps,
        "episodes": total_episodes,
        "successful_episodes": 15,
        "failed_episodes": 15,
        "frames": total_frames,
        "videos": total_episodes * 3,
        "state_dim": info["features"]["observation.state"]["shape"][0],
        "action_dim": info["features"]["action"]["shape"][0],
        "episode_success_feature": True,
        "video_frame_counts_match_parquet": True,
        "source_datasets_unchanged": True,
        "leading_stationary_trim": report,
        "per_episode": validation_episodes,
    }
    write_json(work / "validation_report.json", validation)

    dataset.rename(backup)
    try:
        work.rename(dataset)
    except Exception:
        backup.rename(dataset)
        raise
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
