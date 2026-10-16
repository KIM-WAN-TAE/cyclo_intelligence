#!/usr/bin/env python3
"""Physically trim curated MP4 files and their timestamp sidecars.

The MCAP files are intentionally left untouched.  For each camera, the first
kept video frame is the first timestamp-sidecar row whose header timestamp is
at or after the episode's ``trim_start_time`` from ``curation_manifest.json``.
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    }


def _selected_source_digest(
    root: Path,
    episode_indices: list[int],
) -> dict[str, str]:
    paths = [path for path in root.iterdir() if path.is_file()]
    for episode_index in episode_indices:
        episode = root / str(episode_index)
        if not episode.is_dir():
            raise FileNotFoundError(episode)
        paths.extend(path for path in episode.rglob("*") if path.is_file())
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(paths)
    }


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
    value = result.stdout.strip()
    if not value or value == "N/A":
        raise RuntimeError(f"ffprobe did not return a frame count: {path}")
    return int(value)


def _trim_video(source: Path, destination: Path, start_frame: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            f"trim=start_frame={start_frame},setpts=PTS-STARTPTS",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(destination),
        ],
        check=True,
    )


def _trim_sidecar(source: Path, destination: Path, start_frame: int) -> int:
    table = pq.ParquetFile(source).read()
    trimmed = table.slice(start_frame)
    frame_index = pa.array(
        np.arange(trimmed.num_rows, dtype=np.int32),
        type=pa.int32(),
    )
    index_column = trimmed.schema.get_field_index("frame_index")
    if index_column < 0:
        raise RuntimeError(f"frame_index column missing: {source}")
    trimmed = trimmed.set_column(index_column, "frame_index", frame_index)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(trimmed, destination, compression="snappy")
    return int(trimmed.num_rows)


def _first_frame_at_or_after(table: pa.Table, timestamp_ns: int) -> int:
    stamps = np.asarray(table["header_stamp_ns"].to_numpy(), dtype=np.int64)
    if len(stamps) == 0:
        raise RuntimeError("empty timestamp sidecar")
    if np.any(np.diff(stamps) < 0):
        raise RuntimeError("header_stamp_ns is not monotonically increasing")
    index = int(np.searchsorted(stamps, timestamp_ns, side="left"))
    if index >= len(stamps):
        raise RuntimeError("trim start is after the final camera frame")
    return index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--restore-media-from-source",
        action="store_true",
        help="restore selected MP4/sidecar files before materializing the trim",
    )
    args = parser.parse_args()

    curated = args.curated.resolve()
    source = args.source.resolve()
    if curated == source:
        raise ValueError("curated and source paths must differ")
    if not curated.is_dir() or not source.is_dir():
        raise FileNotFoundError("source or curated dataset directory is missing")

    manifest_path = curated / "curation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("materialization", {}).get("status") == "passed":
        raise RuntimeError("this curated dataset is already physically trimmed")

    selected_indices = [
        int(item["source_episode_index"]) for item in manifest["episodes"]
    ]
    if args.restore_media_from_source:
        for episode_index in selected_indices:
            source_video_root = source / str(episode_index) / "videos"
            for source_media in sorted(source_video_root.rglob("*.mp4")) + sorted(
                source_video_root.rglob("*_timestamps.parquet")
            ):
                destination = curated / source_media.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_media, destination)

    # The source recorder may keep adding later episodes.  Only the root files
    # and the selected, already-complete episodes are part of this curation.
    source_before = _selected_source_digest(source, selected_indices)
    mcap_before = {
        str(path.relative_to(curated)): _sha256(path)
        for path in sorted(curated.rglob("*.mcap"))
    }

    stage = curated / ".physical_trim_stage"
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir()

    camera_reports: list[dict[str, Any]] = []
    staged_replacements: list[tuple[Path, Path]] = []
    try:
        for episode_report in manifest["episodes"]:
            episode_index = int(episode_report["source_episode_index"])
            trim_start_ns = int(round(float(episode_report["trim_start_time"]) * 1e9))
            video_root = curated / str(episode_index) / "videos"
            sidecars = sorted(video_root.rglob("*_timestamps.parquet"))
            if not sidecars:
                raise RuntimeError(f"episode {episode_index}: no timestamp sidecars")

            episode_cameras: list[dict[str, Any]] = []
            for sidecar in sidecars:
                camera = sidecar.stem.removesuffix("_timestamps")
                video = sidecar.with_name(f"{camera}.mp4")
                if not video.is_file():
                    raise FileNotFoundError(video)
                if video.stat().st_ino == (
                    source / video.relative_to(curated)
                ).stat().st_ino:
                    raise RuntimeError(f"curated video is hard-linked to source: {video}")

                table = pq.ParquetFile(sidecar).read()
                input_sidecar_frames = int(table.num_rows)
                input_video_frames = _video_frame_count(video)
                if input_video_frames != input_sidecar_frames:
                    raise RuntimeError(
                        f"pre-trim frame mismatch for {video}: "
                        f"video={input_video_frames}, sidecar={input_sidecar_frames}"
                    )

                start_frame = _first_frame_at_or_after(table, trim_start_ns)
                expected_frames = input_sidecar_frames - start_frame
                relative_video = video.relative_to(curated)
                relative_sidecar = sidecar.relative_to(curated)
                staged_video = stage / relative_video
                staged_sidecar = stage / relative_sidecar

                _trim_video(video, staged_video, start_frame)
                output_sidecar_frames = _trim_sidecar(
                    sidecar, staged_sidecar, start_frame
                )
                output_video_frames = _video_frame_count(staged_video)
                output_table = pq.ParquetFile(staged_sidecar).read()
                output_indices = output_table["frame_index"].to_pylist()
                if (
                    output_video_frames != expected_frames
                    or output_sidecar_frames != expected_frames
                    or output_indices != list(range(expected_frames))
                ):
                    raise RuntimeError(
                        f"post-trim validation failed for {video}: "
                        f"expected={expected_frames}, video={output_video_frames}, "
                        f"sidecar={output_sidecar_frames}"
                    )

                headers = table["header_stamp_ns"].to_pylist()
                camera_report = {
                    "camera": camera,
                    "input_frames": input_video_frames,
                    "start_frame_in_original_video": start_frame,
                    "first_kept_header_stamp_ns": int(headers[start_frame]),
                    "trim_start_time_ns": trim_start_ns,
                    "first_frame_offset_ms": (
                        int(headers[start_frame]) - trim_start_ns
                    ) / 1_000_000.0,
                    "output_video_frames": output_video_frames,
                    "output_sidecar_rows": output_sidecar_frames,
                    "sidecar_frame_index_rebased_to_zero": True,
                }
                episode_cameras.append(camera_report)
                camera_reports.append({"episode": episode_index, **camera_report})
                staged_replacements.extend(
                    [(staged_video, video), (staged_sidecar, sidecar)]
                )

            episode_report["materialized_video_trim"] = {
                "cutoff_basis": "first header_stamp_ns >= trim_start_time",
                "cameras": episode_cameras,
            }

        # Commit only after every staged MP4 and sidecar has passed validation.
        for staged_path, destination in staged_replacements:
            staged_path.replace(destination)

        source_after = _selected_source_digest(source, selected_indices)
        if source_before != source_after:
            raise RuntimeError("source dataset changed during materialization")
        mcap_after = {
            str(path.relative_to(curated)): _sha256(path)
            for path in sorted(curated.rglob("*.mcap"))
        }
        if mcap_before != mcap_after:
            raise RuntimeError("curated MCAP files changed during materialization")

        total_input = sum(item["input_frames"] for item in camera_reports)
        total_output = sum(item["output_video_frames"] for item in camera_reports)
        materialized_at = datetime.now(timezone.utc).isoformat()
        manifest["materialization"] = {
            "status": "passed",
            "format": "cyclo.physical_video_sidecar_trim/v1",
            "materialized_at": materialized_at,
            "cutoff_basis": "first sidecar header_stamp_ns >= trim_start_time",
            "video_reencoded": True,
            "video_encoder": "libx264 crf=18 preset=medium",
            "mcap_rewritten": False,
            "source_untouched": True,
            "camera_streams": len(camera_reports),
            "total_input_frames": total_input,
            "total_output_frames": total_output,
        }
        _write_json(manifest_path, manifest)

        validation = {
            "status": "passed",
            "validated_at": materialized_at,
            "format": "physical MP4 and timestamp-sidecar trim",
            "episodes": len(manifest["episodes"]),
            "camera_streams": len(camera_reports),
            "cutoff_basis": "first sidecar header_stamp_ns >= trim_start_time",
            "source_sha256_unchanged": True,
            "curated_mcap_sha256_unchanged": True,
            "mcap_rewritten": False,
            "videos_reencoded": True,
            "sidecar_frame_indices_rebased_to_zero": True,
            "total_input_frames": total_input,
            "total_output_frames": total_output,
            "total_removed_frames": total_input - total_output,
            "per_camera": camera_reports,
        }
        _write_json(curated / "validation_report.json", validation)
        print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
    finally:
        if stage.exists():
            shutil.rmtree(stage)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
