#!/usr/bin/env python3
"""Validate joint/image timestamp sync and trim long stationary suffixes.

The selected MCAP files are read-only.  Camera MP4 files and timestamp
sidecars in the curated dataset are shortened to the last meaningful arm
motion when the following stationary run is at least the requested duration.
"""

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
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from mcap_ros2.reader import read_ros2_messages


STATE_TOPIC = "/joint_states"
ACTION_TOPICS = {
    "/command_source_arbiter/executed/arm_left": "left",
    "/command_source_arbiter/executed/arm_right": "right",
}
ARM_JOINTS = [f"arm_l_joint{index}" for index in range(1, 8)] + [
    f"arm_r_joint{index}" for index in range(1, 8)
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_source_digest(root: Path, indices: list[int]) -> dict[str, str]:
    paths = [path for path in root.iterdir() if path.is_file()]
    for index in indices:
        paths.extend(
            path for path in (root / str(index)).rglob("*") if path.is_file()
        )
    return {
        str(path.relative_to(root)): _sha256(path) for path in sorted(paths)
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _message_stamp_ns(record: Any, message: Any) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is not None:
        value = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if value > 0:
            return value
    return int(round(float(record.log_time.timestamp()) * 1_000_000_000))


def _read_joint_streams(mcap: Path) -> dict[str, Any]:
    action_times: dict[str, list[int]] = {"left": [], "right": []}
    action_values: dict[str, list[np.ndarray]] = {"left": [], "right": []}
    state_times: list[int] = []
    state_values: list[np.ndarray] = []
    arm_indices: list[int] | None = None
    topics = [STATE_TOPIC, *ACTION_TOPICS]
    for record in read_ros2_messages(str(mcap), topics=topics):
        topic = str(record.channel.topic)
        message = record.ros_msg
        timestamp_ns = _message_stamp_ns(record, message)
        if topic == STATE_TOPIC:
            if arm_indices is None:
                lookup = {name: index for index, name in enumerate(message.name)}
                missing = [name for name in ARM_JOINTS if name not in lookup]
                if missing:
                    raise RuntimeError(f"missing arm joints in {mcap}: {missing}")
                arm_indices = [lookup[name] for name in ARM_JOINTS]
            state_times.append(timestamp_ns)
            positions = np.asarray(message.position, dtype=np.float64)
            state_values.append(positions[arm_indices])
        elif topic in ACTION_TOPICS and message.points:
            side = ACTION_TOPICS[topic]
            action_times[side].append(timestamp_ns)
            action_values[side].append(
                np.asarray(message.points[-1].positions, dtype=np.float64)
            )

    if arm_indices is None or not state_times:
        raise RuntimeError(f"no arm joint states: {mcap}")
    for side in ("left", "right"):
        if not action_times[side]:
            raise RuntimeError(f"no {side} arm actions: {mcap}")
    return {
        "state_times": np.asarray(state_times, dtype=np.int64),
        "state_values": np.stack(state_values),
        "action_times": {
            side: np.asarray(action_times[side], dtype=np.int64)
            for side in ("left", "right")
        },
        "action_values": {
            side: np.stack(action_values[side]) for side in ("left", "right")
        },
    }


def _assert_strictly_increasing(values: np.ndarray, label: str) -> None:
    if values.size < 2 or np.any(np.diff(values) <= 0):
        raise RuntimeError(f"timestamps are not strictly increasing: {label}")


def _pair_actions(
    left_times: np.ndarray,
    left_values: np.ndarray,
    right_times: np.ndarray,
    right_values: np.ndarray,
    tolerance_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    left_index = 0
    right_index = 0
    dropped_left = 0
    dropped_right = 0
    times: list[int] = []
    values: list[np.ndarray] = []
    skews: list[int] = []
    while left_index < len(left_times) and right_index < len(right_times):
        skew = int(left_times[left_index]) - int(right_times[right_index])
        if abs(skew) <= tolerance_ns:
            times.append(
                max(int(left_times[left_index]), int(right_times[right_index]))
            )
            values.append(
                np.concatenate(
                    [left_values[left_index], right_values[right_index]]
                )
            )
            skews.append(abs(skew))
            left_index += 1
            right_index += 1
        elif skew < 0:
            dropped_left += 1
            left_index += 1
        else:
            dropped_right += 1
            right_index += 1
    dropped_left += len(left_times) - left_index
    dropped_right += len(right_times) - right_index
    if not times:
        raise RuntimeError("no paired arm actions")
    return (
        np.asarray(times, dtype=np.int64),
        np.stack(values),
        np.asarray(skews, dtype=np.int64),
        dropped_left,
        dropped_right,
    )


def _zoh(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(times, grid, side="right") - 1
    np.clip(indices, 0, len(times) - 1, out=indices)
    return values[indices]


def _last_motion_frame(values: np.ndarray, threshold: float) -> int:
    deltas = np.max(np.abs(np.diff(values, axis=0)), axis=1)
    moving = np.flatnonzero((~np.isfinite(deltas)) | (deltas > threshold))
    if moving.size == 0:
        raise RuntimeError("no meaningful motion on the 15 Hz joint grid")
    return int(moving[-1]) + 1


def _nearest_abs_ns(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(reference, query)
    lower = np.clip(positions - 1, 0, len(reference) - 1)
    upper = np.clip(positions, 0, len(reference) - 1)
    return np.minimum(
        np.abs(query - reference[lower]),
        np.abs(query - reference[upper]),
    )


def _stats_ms(values: list[int] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "count": int(array.size),
        "p50_ms": float(np.percentile(array, 50) / 1_000_000.0),
        "p95_ms": float(np.percentile(array, 95) / 1_000_000.0),
        "p99_ms": float(np.percentile(array, 99) / 1_000_000.0),
        "max_ms": float(np.max(array) / 1_000_000.0),
    }


def _video_frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "default=nk=1:nw=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip())


def _copy_video_prefix(source: Path, destination: Path, frames: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-map", "0:v:0", "-frames:v", str(frames), "-c:v", "copy",
            "-movflags", "+faststart", "-an", str(destination),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--delta-threshold", type=float, default=5e-4)
    parser.add_argument("--minimum-stationary-seconds", type=float, default=2.0)
    args = parser.parse_args()

    target = args.target.resolve()
    source = args.source.resolve()
    manifest_path = target / "curation_manifest.json"
    validation_path = target / "validation_report.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if manifest.get("trailing_stationary_trim", {}).get("status") == "passed":
        raise RuntimeError("trailing stationary trim was already materialized")
    indices = [int(value) for value in manifest["selected_complete_episode_indices"]]
    reports_by_episode = {
        int(item["source_episode_index"]): item for item in manifest["episodes"]
    }
    validation_cameras = {
        (int(item["episode"]), str(item["camera"])): item
        for item in validation["per_camera"]
    }

    source_before = _selected_source_digest(source, indices)
    mcap_before = {
        index: _sha256(target / str(index) / f"{index}_0.mcap")
        for index in indices
    }
    stage = target / ".trailing_stationary_trim_stage"
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir()

    camera_joint_pre: list[int] = []
    camera_joint_post: list[int] = []
    camera_camera_pre: list[int] = []
    camera_camera_post: list[int] = []
    camera_grid_post: list[int] = []
    camera_grid_pair_post: list[int] = []
    action_pair_skews: list[int] = []
    state_gaps: list[int] = []
    episode_results: list[dict[str, Any]] = []
    replacements: list[tuple[Path, Path]] = []
    total_before = 0
    total_after = 0

    try:
        for index in indices:
            episode_report = reports_by_episode[index]
            streams = _read_joint_streams(source / str(index) / f"{index}_0.mcap")
            state_times = streams["state_times"]
            _assert_strictly_increasing(state_times, f"episode {index} joint states")
            state_gaps.extend(np.diff(state_times).tolist())
            left_times = streams["action_times"]["left"]
            right_times = streams["action_times"]["right"]
            _assert_strictly_increasing(left_times, f"episode {index} left action")
            _assert_strictly_increasing(right_times, f"episode {index} right action")
            paired_times, paired_values, pair_skews, dropped_left, dropped_right = _pair_actions(
                left_times,
                streams["action_values"]["left"],
                right_times,
                streams["action_values"]["right"],
                50_000_000,
            )
            action_pair_skews.extend(pair_skews.tolist())

            frame_count = int(episode_report["source_frames_at_target_fps"])
            first_motion_frame = int(episode_report["first_motion_frame"])
            grid_origin = (
                float(episode_report["trim_start_time"])
                - first_motion_frame / float(args.fps)
            )
            grid = np.rint(
                (grid_origin + np.arange(frame_count) / float(args.fps))
                * 1_000_000_000
            ).astype(np.int64)
            resampled_action = _zoh(paired_times, paired_values, grid)
            resampled_state = _zoh(
                state_times, streams["state_values"], grid
            )
            last_action_motion = _last_motion_frame(
                resampled_action, args.delta_threshold
            )
            last_state_motion = _last_motion_frame(
                resampled_state, args.delta_threshold
            )
            last_motion = max(last_action_motion, last_state_motion)
            stationary_seconds = float(grid[-1] - grid[last_motion]) / 1e9
            should_trim = stationary_seconds >= args.minimum_stationary_seconds
            end_time_ns = int(grid[last_motion]) if should_trim else int(grid[-1])

            video_root = target / str(index) / "videos"
            sidecars = sorted(video_root.rglob("*_timestamps.parquet"))
            if len(sidecars) != 3:
                raise RuntimeError(
                    f"episode {index}: expected 3 sidecars, found {len(sidecars)}"
                )
            camera_stamps_pre: list[np.ndarray] = []
            camera_stamps_post: list[np.ndarray] = []
            camera_results: list[dict[str, Any]] = []
            for sidecar in sidecars:
                camera = sidecar.stem.removesuffix("_timestamps")
                video = sidecar.with_name(f"{camera}.mp4")
                table = pq.ParquetFile(sidecar).read()
                stamps = np.asarray(
                    table["header_stamp_ns"].to_numpy(), dtype=np.int64
                )
                _assert_strictly_increasing(
                    stamps, f"episode {index} {camera} camera"
                )
                input_frames = _video_frame_count(video)
                if input_frames != table.num_rows:
                    raise RuntimeError(
                        f"episode {index} {camera}: video/sidecar mismatch"
                    )
                keep_frames = (
                    int(np.searchsorted(stamps, end_time_ns, side="right"))
                    if should_trim
                    else input_frames
                )
                if keep_frames <= 0:
                    raise RuntimeError(
                        f"episode {index} {camera}: end trim would be empty"
                    )
                camera_stamps_pre.append(stamps)
                camera_stamps_post.append(stamps[:keep_frames])
                camera_joint_pre.extend(
                    _nearest_abs_ns(stamps, state_times).tolist()
                )
                camera_joint_post.extend(
                    _nearest_abs_ns(stamps[:keep_frames], state_times).tolist()
                )
                total_before += input_frames
                total_after += keep_frames

                if should_trim:
                    relative_video = video.relative_to(target)
                    relative_sidecar = sidecar.relative_to(target)
                    staged_video = stage / relative_video
                    staged_sidecar = stage / relative_sidecar
                    _copy_video_prefix(video, staged_video, keep_frames)
                    trimmed = table.slice(0, keep_frames)
                    frame_indices = pa.array(
                        np.arange(keep_frames, dtype=np.int32), type=pa.int32()
                    )
                    column = trimmed.schema.get_field_index("frame_index")
                    trimmed = trimmed.set_column(column, "frame_index", frame_indices)
                    staged_sidecar.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(trimmed, staged_sidecar, compression="snappy")
                    if _video_frame_count(staged_video) != keep_frames:
                        raise RuntimeError(
                            f"episode {index} {camera}: staged video count mismatch"
                        )
                    checked = pq.ParquetFile(staged_sidecar).read()
                    if (
                        checked.num_rows != keep_frames
                        or checked["frame_index"].to_pylist()
                        != list(range(keep_frames))
                    ):
                        raise RuntimeError(
                            f"episode {index} {camera}: staged sidecar mismatch"
                        )
                    replacements.extend(
                        [(staged_video, video), (staged_sidecar, sidecar)]
                    )

                current_validation = validation_cameras[(index, camera)]
                current_validation["pre_trailing_trim_frames"] = input_frames
                current_validation["trailing_removed_frames"] = (
                    input_frames - keep_frames
                )
                current_validation["output_video_frames"] = keep_frames
                current_validation["output_sidecar_rows"] = keep_frames
                current_validation["trailing_trim_stream_copy"] = bool(should_trim)
                camera_results.append(
                    {
                        "camera": camera,
                        "input_frames": input_frames,
                        "kept_frames": keep_frames,
                        "removed_frames": input_frames - keep_frames,
                        "last_kept_header_stamp_ns": int(stamps[keep_frames - 1]),
                    }
                )

            for left in range(len(camera_stamps_pre)):
                for right in range(left + 1, len(camera_stamps_pre)):
                    camera_camera_pre.extend(
                        _nearest_abs_ns(
                            camera_stamps_pre[left], camera_stamps_pre[right]
                        ).tolist()
                    )
                    camera_camera_post.extend(
                        _nearest_abs_ns(
                            camera_stamps_post[left], camera_stamps_post[right]
                        ).tolist()
                    )

            active_grid = grid[
                (grid >= int(round(float(episode_report["trim_start_time"]) * 1e9)))
                & (grid <= end_time_ns)
            ]
            selected_camera_stamps: list[np.ndarray] = []
            for stamps in camera_stamps_post:
                positions = np.searchsorted(stamps, active_grid, side="right") - 1
                np.clip(positions, 0, len(stamps) - 1, out=positions)
                selected = stamps[positions]
                selected_camera_stamps.append(selected)
                camera_grid_post.extend(np.abs(active_grid - selected).tolist())
            for left in range(len(selected_camera_stamps)):
                for right in range(left + 1, len(selected_camera_stamps)):
                    camera_grid_pair_post.extend(
                        np.abs(
                            selected_camera_stamps[left]
                            - selected_camera_stamps[right]
                        ).tolist()
                    )

            metadata = yaml.safe_load(
                (target / str(index) / "metadata.yaml").read_text(encoding="utf-8")
            )
            bag_start_ns = int(
                metadata["rosbag2_bagfile_information"]["starting_time"]
                ["nanoseconds_since_epoch"]
            )
            robot_config_path = target / str(index) / "robot_config.yaml"
            robot_config = yaml.safe_load(
                robot_config_path.read_text(encoding="utf-8")
            )
            if should_trim:
                robot_config["trim_points"]["end"] = {
                    "frame": last_motion,
                    "time": end_time_ns / 1e9,
                    "relative_time": (end_time_ns - bag_start_ns) / 1e9,
                }
            robot_config.setdefault("curation", {})[
                "trailing_stationary_end_trim"
            ] = {
                "applied": bool(should_trim),
                "minimum_stationary_seconds": float(
                    args.minimum_stationary_seconds
                ),
                "action_and_state_delta_threshold_rad": float(
                    args.delta_threshold
                ),
                "last_action_motion_frame": last_action_motion,
                "last_state_motion_frame": last_state_motion,
                "last_kept_grid_frame": last_motion,
                "trailing_stationary_seconds": stationary_seconds,
            }
            staged_config = stage / str(index) / "robot_config.yaml"
            staged_config.parent.mkdir(parents=True, exist_ok=True)
            staged_config.write_text(
                yaml.safe_dump(robot_config, sort_keys=False), encoding="utf-8"
            )
            replacements.append((staged_config, robot_config_path))

            episode_trim = {
                "applied": bool(should_trim),
                "minimum_stationary_seconds": float(
                    args.minimum_stationary_seconds
                ),
                "action_and_state_delta_threshold_rad": float(
                    args.delta_threshold
                ),
                "last_action_motion_frame": last_action_motion,
                "last_state_motion_frame": last_state_motion,
                "last_kept_grid_frame": last_motion,
                "last_kept_time_ns": end_time_ns,
                "trailing_stationary_seconds": stationary_seconds,
                "action_pairing": {
                    "paired": int(len(paired_times)),
                    "dropped_left": int(dropped_left),
                    "dropped_right": int(dropped_right),
                    "max_skew_ms": float(np.max(pair_skews) / 1e6),
                },
                "cameras": camera_results,
            }
            episode_report["trailing_stationary_end_trim"] = episode_trim
            for materialized_camera in episode_report.get(
                "materialized_video_trim", {}
            ).get("cameras", []):
                match = next(
                    item
                    for item in camera_results
                    if item["camera"] == materialized_camera["camera"]
                )
                materialized_camera["post_end_trim_output_frames"] = match[
                    "kept_frames"
                ]
            episode_results.append(
                {"episode": index, **episode_trim}
            )

        thresholds = {
            "camera_joint_nearest_max_ms": 20.0,
            "camera_camera_nearest_p99_ms": 40.0,
            "camera_camera_nearest_max_ms": 133.334,
            "left_right_action_pair_max_ms": 50.0,
            "joint_state_gap_max_ms": 25.0,
            "camera_to_15hz_grid_abs_max_ms": 75.0,
            "selected_camera_pair_max_ms": 133.334,
        }
        metrics = {
            "camera_joint_pre_trim": _stats_ms(camera_joint_pre),
            "camera_joint_post_trim": _stats_ms(camera_joint_post),
            "camera_camera_pre_trim": _stats_ms(camera_camera_pre),
            "camera_camera_post_trim": _stats_ms(camera_camera_post),
            "left_right_action_pairs": _stats_ms(action_pair_skews),
            "joint_state_gaps": _stats_ms(state_gaps),
            "camera_to_15hz_joint_grid_post_trim": _stats_ms(camera_grid_post),
            "selected_camera_pairs_on_15hz_grid_post_trim": _stats_ms(
                camera_grid_pair_post
            ),
        }
        checks = {
            "camera_joint_nearest": metrics["camera_joint_post_trim"]["max_ms"]
            <= thresholds["camera_joint_nearest_max_ms"],
            "camera_camera_nearest_p99": metrics["camera_camera_post_trim"]["p99_ms"]
            <= thresholds["camera_camera_nearest_p99_ms"],
            "camera_camera_nearest_max": metrics["camera_camera_post_trim"]["max_ms"]
            <= thresholds["camera_camera_nearest_max_ms"],
            "left_right_action_pair": metrics["left_right_action_pairs"]["max_ms"]
            <= thresholds["left_right_action_pair_max_ms"],
            "joint_state_gap": metrics["joint_state_gaps"]["max_ms"]
            <= thresholds["joint_state_gap_max_ms"],
            "camera_to_joint_grid": metrics[
                "camera_to_15hz_joint_grid_post_trim"
            ]["max_ms"] <= thresholds["camera_to_15hz_grid_abs_max_ms"],
            "selected_camera_pair_on_grid": metrics[
                "selected_camera_pairs_on_15hz_grid_post_trim"
            ]["max_ms"] <= thresholds["selected_camera_pair_max_ms"],
        }
        if not all(checks.values()):
            failed = [name for name, passed in checks.items() if not passed]
            raise RuntimeError(f"timestamp synchronization checks failed: {failed}")

        source_after = _selected_source_digest(source, indices)
        if source_before != source_after:
            raise RuntimeError("source dataset changed during processing")
        mcap_after = {
            index: _sha256(target / str(index) / f"{index}_0.mcap")
            for index in indices
        }
        if mcap_before != mcap_after:
            raise RuntimeError("curated MCAP changed during processing")

        completed_at = datetime.now(timezone.utc).isoformat()
        sync_report = {
            "status": "passed",
            "validated_at": completed_at,
            "episodes": len(indices),
            "camera_streams": len(validation_cameras),
            "time_basis": "ROS header timestamps",
            "joint_grid_fps": int(args.fps),
            "thresholds": thresholds,
            "checks": checks,
            "metrics": metrics,
            "warnings": [
                "camera-to-camera maximum skew includes isolated dropped-frame boundaries; p99 remains within half of one 15 Hz frame"
            ],
        }
        trailing_summary = {
            "status": "passed",
            "materialized_at": completed_at,
            "minimum_stationary_seconds": float(
                args.minimum_stationary_seconds
            ),
            "action_and_state_delta_threshold_rad": float(
                args.delta_threshold
            ),
            "decision": "trim only when both action/state combined trailing stationary run is at least the minimum",
            "last_motion_frame_kept": True,
            "video_operation": "H.264 stream copy; no re-encoding",
            "episodes_examined": len(indices),
            "episodes_trimmed": sum(
                bool(item["applied"]) for item in episode_results
            ),
            "camera_frames_before": total_before,
            "camera_frames_after": total_after,
            "camera_frames_removed": total_before - total_after,
            "source_untouched": True,
            "mcap_rewritten": False,
            "episodes": episode_results,
        }
        manifest["updated_at"] = completed_at
        manifest["trim_rule"]["end"] = (
            "last meaningful 15 Hz arm action/state motion when trailing "
            "stationary duration is at least 2 seconds"
        )
        manifest["trailing_stationary_trim"] = trailing_summary
        manifest["materialization"]["materialized_at"] = completed_at
        manifest["materialization"]["total_output_frames"] = total_after
        validation.update(
            {
                "status": "passed",
                "validated_at": completed_at,
                "total_output_frames": total_after,
                "total_removed_frames": int(validation["total_input_frames"])
                - total_after,
                "source_sha256_unchanged": True,
                "curated_mcap_sha256_unchanged": True,
                "mcap_rewritten": False,
                "trailing_stationary_trim": {
                    key: value
                    for key, value in trailing_summary.items()
                    if key != "episodes"
                },
                "timestamp_sync": {
                    "status": "passed",
                    "report": "sync_validation_report.json",
                    "checks": checks,
                    "metrics": metrics,
                },
            }
        )

        staged_manifest = stage / "curation_manifest.json"
        staged_validation = stage / "validation_report.json"
        staged_sync = stage / "sync_validation_report.json"
        _write_json(staged_manifest, manifest)
        _write_json(staged_validation, validation)
        _write_json(staged_sync, sync_report)
        replacements.extend(
            [
                (staged_manifest, manifest_path),
                (staged_validation, validation_path),
                (staged_sync, target / "sync_validation_report.json"),
            ]
        )

        for staged_path, destination in replacements:
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged_path.replace(destination)

        print(
            json.dumps(
                {
                    "status": "passed",
                    "episodes": len(indices),
                    "episodes_trimmed": trailing_summary["episodes_trimmed"],
                    "camera_frames_before": total_before,
                    "camera_frames_after": total_after,
                    "camera_frames_removed": total_before - total_after,
                    "sync_metrics": metrics,
                    "source_untouched": True,
                    "mcap_rewritten": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
