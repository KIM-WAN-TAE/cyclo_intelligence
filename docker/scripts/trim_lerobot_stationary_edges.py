#!/usr/bin/env python3
"""Create a LeRobot v2.1 dataset with stationary episode edges removed.

The source dataset is never modified.  Episode data, videos, annotations, and
frame-reuse metadata are sliced to the same frame interval.  Existing RLT
replay artifacts are deliberately excluded so the derived dataset cannot use
features generated for the unsliced source.
"""

from __future__ import annotations

import argparse
import hashlib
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_fingerprints(root: Path) -> dict[str, str]:
    paths = [
        root / "info.json",
        root / "meta/info.json",
        root / "meta/episodes.jsonl",
        root / "meta/episodes_stats.jsonl",
    ]
    return {
        str(path.relative_to(root)): sha256(path)
        for path in paths
        if path.is_file()
    }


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


def trim_video(
    source: Path,
    destination: Path,
    start_frame: int,
    end_frame: int,
    fps: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.edge-trim.mp4")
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
            f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS",
            "-r",
            str(fps),
            "-frames:v",
            str(end_frame - start_frame),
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


def motion_bounds(
    actions: np.ndarray,
    motion_columns: list[int],
    window: int,
    threshold: float,
) -> tuple[int, int, float, float]:
    if len(actions) < window:
        raise RuntimeError(f"episode has only {len(actions)} frames; window={window}")
    motion = actions[:, motion_columns]
    ranges = np.asarray(
        [
            float(np.ptp(motion[start : start + window], axis=0).max())
            for start in range(len(motion) - window + 1)
        ]
    )
    meaningful = np.flatnonzero(ranges >= threshold)
    if meaningful.size == 0:
        raise RuntimeError(
            f"no {window}-frame action window reaches {threshold:.6f} rad"
        )
    start = int(meaningful[0])
    end = int(meaningful[-1]) + window
    return start, end, float(ranges[meaningful[0]]), float(ranges[meaningful[-1]])


def shift_annotation(
    annotation: dict[str, Any], start_frame: int, end_frame: int
) -> None:
    new_length = end_frame - start_frame
    metadata = annotation.get("meta_data", {})
    metadata["task_duration"] = new_length
    metadata["valid_duration"] = [0, new_length]
    for key in ("skill_annotation", "sub_task_annotation"):
        if key not in annotation:
            continue
        transformed = []
        for row in annotation[key]:
            old_start, old_end = map(int, row["frame_duration"])
            clipped_start = max(start_frame, old_start)
            clipped_end = min(end_frame, old_end)
            if clipped_end <= clipped_start:
                continue
            item = dict(row)
            item["frame_duration"] = [
                clipped_start - start_frame,
                clipped_end - start_frame,
            ]
            transformed.append(item)
        annotation[key] = transformed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--motion-threshold-rad", type=float, default=5e-3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    staging = output.with_name(f".{output.name}.building")
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists() or staging.exists():
        raise FileExistsError(f"output or staging path already exists: {output}, {staging}")
    if args.window < 2 or args.motion_threshold_rad <= 0:
        raise ValueError("window must be >= 2 and motion threshold must be positive")

    source_fingerprints = metadata_fingerprints(source)
    info = load_json(source / "meta/info.json")
    fps = int(info["fps"])
    total_episodes = int(info["total_episodes"])
    action_names = list(info["features"]["action"]["names"])
    motion_columns = [
        index for index, name in enumerate(action_names) if "gripper" not in name
    ]
    if not motion_columns:
        raise RuntimeError("no non-gripper action columns found")

    source_tables: dict[int, pa.Table] = {}
    bounds: dict[int, tuple[int, int]] = {}
    trim_rows: list[dict[str, Any]] = []
    for episode in range(total_episodes):
        path = source / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        table = pq.read_table(path)
        source_tables[episode] = table
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        start, end, first_range, last_range = motion_bounds(
            actions,
            motion_columns,
            args.window,
            args.motion_threshold_rad,
        )
        bounds[episode] = (start, end)
        trim_rows.append(
            {
                "episode_index": episode,
                "episode_success": bool(table["episode_success"][0].as_py()),
                "original_frames": int(table.num_rows),
                "start_frame_inclusive": start,
                "end_frame_exclusive": end,
                "removed_leading_frames": start,
                "removed_trailing_frames": int(table.num_rows) - end,
                "filtered_frames": end - start,
                "first_10_action_range_rad": first_range,
                "last_10_action_range_rad": last_range,
            }
        )

    shutil.copytree(
        source,
        staging,
        copy_function=shutil.copy2,
        ignore=shutil.ignore_patterns("rlt", "*.tmp"),
    )

    tables: dict[int, pa.Table] = {}
    lengths: dict[int, int] = {}
    global_index = 0
    for episode in range(total_episodes):
        start, end = bounds[episode]
        table = source_tables[episode].slice(start, end - start)
        count = int(table.num_rows)
        table = replace_column(
            table,
            "timestamp",
            pa.array(np.arange(count, dtype=np.float64) / fps, type=pa.float64()),
        )
        if "frame_index" in table.column_names:
            table = replace_column(
                table,
                "frame_index",
                pa.array(np.arange(count, dtype=np.int64), type=pa.int64()),
            )
        table = replace_column(
            table,
            "index",
            pa.array(
                np.arange(global_index, global_index + count, dtype=np.int64),
                type=pa.int64(),
            ),
        )
        destination = staging / (
            f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        )
        temporary = destination.with_name(f".{destination.name}.tmp")
        pq.write_table(table, temporary, compression="snappy", version="2.6")
        os.replace(temporary, destination)
        tables[episode] = table
        lengths[episode] = count
        global_index += count

    camera_dirs = sorted(path for path in (source / "videos").glob("chunk-*/*") if path.is_dir())
    camera_names = sorted({path.name for path in camera_dirs})
    if len(camera_names) != 3:
        raise RuntimeError(f"expected 3 camera directories, got {camera_names}")
    for episode in range(total_episodes):
        start, end = bounds[episode]
        for camera_name in camera_names:
            relative = Path(
                f"videos/chunk-{episode // 1000:03d}/{camera_name}/episode_{episode:06d}.mp4"
            )
            trim_video(source / relative, staging / relative, start, end, fps)
            frames = probe_frames(staging / relative)
            if frames != lengths[episode]:
                raise RuntimeError(
                    f"video length mismatch for {relative}: {frames} != {lengths[episode]}"
                )

        annotation_path = staging / (
            f"annotations/chunk-{episode // 1000:03d}/episode_{episode:06d}.json"
        )
        if annotation_path.is_file():
            annotation = load_json(annotation_path)
            shift_annotation(annotation, start, end)
            write_json(annotation_path, annotation, indent=4)

    episodes_path = staging / "meta/episodes.jsonl"
    episode_rows = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    for row in episode_rows:
        row["length"] = lengths[int(row["episode_index"])]
    write_jsonl(episodes_path, episode_rows)

    reuse_path = staging / "meta/frame_reuse.parquet"
    if reuse_path.is_file():
        reuse = pq.read_table(reuse_path)
        rows = []
        for row in reuse.to_pylist():
            episode = int(row["episode_index"])
            target = int(row["target_frame_index"])
            start, end = bounds[episode]
            if start <= target < end:
                row["target_frame_index"] = target - start
                rows.append(row)
        replacement = pa.Table.from_pylist(rows, schema=reuse.schema)
        temporary = reuse_path.with_name(f".{reuse_path.name}.tmp")
        pq.write_table(replacement, temporary, compression="snappy", version="2.6")
        os.replace(temporary, reuse_path)

    stats_path = staging / "meta/episodes_stats.jsonl"
    stats_rows = [
        json.loads(line)
        for line in stats_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    global_start = 0
    for row in stats_rows:
        episode = int(row["episode_index"])
        table = tables[episode]
        count = int(table.num_rows)
        stats = row["stats"]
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
        stats["index"] = scalar_stats(
            np.arange(global_start, global_start + count, dtype=np.int64), count
        )
        for name in ("episode_index", "task_index", "episode_success", "subtask_index"):
            if name in table.column_names:
                stats[name] = scalar_stats(np.asarray(table[name].to_pylist()), count)
        for camera_name in camera_names:
            video = staging / (
                f"videos/chunk-{episode // 1000:03d}/{camera_name}/episode_{episode:06d}.mp4"
            )
            stats[camera_name] = video_stats(video)
        global_start += count
    write_jsonl(stats_path, stats_rows)

    total_frames = sum(lengths.values())
    for relative in (Path("meta/info.json"), Path("info.json")):
        current_info = load_json(staging / relative)
        current_info["total_frames"] = total_frames
        if relative.name == "info.json" and relative.parent == Path("."):
            current_info.setdefault("conversion_config", {})[
                "stationary_edge_trim"
            ] = {
                "window_frames": args.window,
                "motion_threshold_rad": args.motion_threshold_rad,
                "motion_columns": [action_names[index] for index in motion_columns],
                "rule": (
                    "retain from first through last action window whose non-gripper "
                    "joint range reaches the threshold"
                ),
            }
        write_json(staging / relative, current_info, indent=4 if relative.parent.name == "meta" else 2)

    report = {
        "status": "passed",
        "format": "cyclo.lerobot_stationary_edge_trim/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(source),
        "output_dataset": str(output),
        "fps": fps,
        "window_frames": args.window,
        "motion_threshold_rad": args.motion_threshold_rad,
        "motion_columns": [action_names[index] for index in motion_columns],
        "original_total_frames": sum(
            int(table.num_rows) for table in source_tables.values()
        ),
        "removed_leading_frames": sum(row["removed_leading_frames"] for row in trim_rows),
        "removed_trailing_frames": sum(row["removed_trailing_frames"] for row in trim_rows),
        "filtered_total_frames": total_frames,
        "source_metadata_sha256": source_fingerprints,
        "episodes": trim_rows,
    }
    write_json(staging / "meta/stationary_edge_trim_report.json", report)

    manifest_path = staging / "meta/rlt_mix_manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        manifest.setdefault("postprocessing", []).append(
            {
                "format": report["format"],
                "created_at": report["created_at"],
                "window_frames": args.window,
                "motion_threshold_rad": args.motion_threshold_rad,
                "original_total_frames": report["original_total_frames"],
                "filtered_total_frames": total_frames,
            }
        )
        write_json(manifest_path, manifest)

    expected_global = 0
    success_count = 0
    validation_episodes = []
    for episode in range(total_episodes):
        path = staging / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        table = pq.read_table(path)
        count = int(table.num_rows)
        indices = np.asarray(table["index"].to_pylist(), dtype=np.int64)
        expected = np.arange(expected_global, expected_global + count, dtype=np.int64)
        if not np.array_equal(indices, expected):
            raise RuntimeError(f"episode {episode}: global index mismatch")
        timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        if len(timestamps) > 1 and not np.allclose(
            np.diff(timestamps), 1.0 / fps, rtol=0.0, atol=1e-6
        ):
            raise RuntimeError(f"episode {episode}: timestamp grid mismatch")
        success_values = set(table["episode_success"].to_pylist())
        if len(success_values) != 1:
            raise RuntimeError(f"episode {episode}: mixed episode_success values")
        episode_success = bool(next(iter(success_values)))
        success_count += int(episode_success)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        first_range = float(
            np.ptp(actions[: args.window, motion_columns], axis=0).max()
        )
        last_range = float(
            np.ptp(actions[-args.window :, motion_columns], axis=0).max()
        )
        if first_range < args.motion_threshold_rad or last_range < args.motion_threshold_rad:
            raise RuntimeError(
                f"episode {episode}: edge action range below threshold: "
                f"first={first_range}, last={last_range}"
            )
        video_counts = {}
        for camera_name in camera_names:
            relative = Path(
                f"videos/chunk-{episode // 1000:03d}/{camera_name}/episode_{episode:06d}.mp4"
            )
            video_counts[str(relative)] = probe_frames(staging / relative)
        if set(video_counts.values()) != {count}:
            raise RuntimeError(f"episode {episode}: video/parquet mismatch")
        validation_episodes.append(
            {
                "episode_index": episode,
                "frames": count,
                "episode_success": episode_success,
                "first_10_action_range_rad": first_range,
                "last_10_action_range_rad": last_range,
                "video_frames": video_counts,
            }
        )
        expected_global += count

    if metadata_fingerprints(source) != source_fingerprints:
        raise RuntimeError("source dataset metadata changed during conversion")
    validation = {
        "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "format": "LeRobot v2.1",
        "fps": fps,
        "episodes": total_episodes,
        "successful_episodes": success_count,
        "failed_episodes": total_episodes - success_count,
        "frames": total_frames,
        "videos": total_episodes * len(camera_names),
        "state_dim": info["features"]["observation.state"]["shape"][0],
        "action_dim": info["features"]["action"]["shape"][0],
        "video_frame_counts_match_parquet": True,
        "source_dataset_unchanged": True,
        "stale_replay_cache_excluded": not (staging / "rlt").exists(),
        "stationary_edge_trim": report,
        "per_episode": validation_episodes,
    }
    write_json(staging / "validation_report.json", validation)
    staging.rename(output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
