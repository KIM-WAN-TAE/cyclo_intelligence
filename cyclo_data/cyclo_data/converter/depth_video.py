"""Convert Cyclo lossless depth bundles to LeRobot depth videos."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from cyclo_data.reader.frame_timestamps import load_frame_timestamps
from cyclo_data.recorder.depth_format import (
    MANIFEST_FILENAME,
    MANIFEST_FORMAT_VERSION,
    STATUS_PROMOTED,
    TIMESTAMPS_FILENAME,
    VIDEO_FILENAME,
)


@dataclass(frozen=True)
class DepthBundle:
    camera: str
    directory: Path
    video: Path
    timestamps: Path
    width: int
    height: int


def discover_depth_bundles(
    episode_dir: Path,
    *,
    segment_stem: str | None = None,
    selected_cameras: Iterable[str] = (),
) -> dict[str, DepthBundle]:
    """Discover verified bundles, optionally restricted to one segment."""
    episode_dir = Path(episode_dir)
    selected = {str(name) for name in selected_cameras if str(name)}
    result: dict[str, DepthBundle] = {}
    for manifest_path in sorted((episode_dir / "depth").rglob(MANIFEST_FILENAME)):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
            continue
        if manifest.get("status") != STATUS_PROMOTED:
            continue
        camera = str(manifest.get("camera_name") or manifest_path.parent.name)
        if selected and camera not in selected:
            continue
        relative = manifest_path.parent.relative_to(episode_dir / "depth")
        if segment_stem is not None and (
            not relative.parts or relative.parts[0] != segment_stem
        ):
            continue
        video = manifest_path.parent / VIDEO_FILENAME
        timestamps = manifest_path.parent / TIMESTAMPS_FILENAME
        if not video.is_file() or not timestamps.is_file():
            continue
        if camera in result:
            raise ValueError(
                f"multiple promoted depth bundles for {camera!r} in "
                f"{episode_dir}; select a segment explicitly"
            )
        result[camera] = DepthBundle(
            camera=camera,
            directory=manifest_path.parent,
            video=video,
            timestamps=timestamps,
            width=int(manifest["width"]),
            height=int(manifest["height"]),
        )
    return result


def quantize_depth_mm(
    depth_mm: np.ndarray,
    *,
    depth_min_m: float,
    depth_max_m: float,
    shift_m: float,
    use_log: bool,
) -> np.ndarray:
    """Apply LeRobot's 12-bit depth quantizer to uint16 millimetres."""
    if depth_max_m <= depth_min_m:
        raise ValueError("depth_max_m must be greater than depth_min_m")
    if use_log and depth_min_m + shift_m <= 0:
        raise ValueError("depth_min_m + depth_shift_m must be positive")

    values = depth_mm.astype(np.float32, copy=False)
    minimum = np.float32(depth_min_m * 1000.0)
    maximum = np.float32(depth_max_m * 1000.0)
    shift = np.float32(shift_m * 1000.0)
    if use_log:
        normalized = (
            np.log(values + shift) - math.log(float(minimum + shift))
        ) / (
            math.log(float(maximum + shift))
            - math.log(float(minimum + shift))
        )
    else:
        normalized = (values - minimum) / (maximum - minimum)
    return np.rint(normalized * 4095.0).clip(0, 4095).astype(np.uint16)


def encode_synced_depth_video(
    bundle: DepthBundle,
    grid_log_times_sec: Sequence[float],
    output_dir: Path,
    *,
    fps: int,
    depth_min_m: float,
    depth_max_m: float,
    shift_m: float,
    use_log: bool,
) -> tuple[Path, np.ndarray]:
    """Causally align, quantize, and encode one promoted depth bundle."""
    grid_ns = np.asarray(
        [int(value * 1_000_000_000) for value in grid_log_times_sec],
        dtype=np.int64,
    )
    timestamps = load_frame_timestamps(bundle.timestamps, bundle.camera)
    indices = timestamps.map_to_grid(grid_ns, time_source="header")
    if indices.size == 0:
        raise ValueError(f"empty target grid for depth camera {bundle.camera}")
    if np.any(np.diff(indices) < 0):
        raise ValueError(
            f"non-monotonic depth frame mapping for {bundle.camera}; "
            "the source timestamp sidecar needs repair"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{bundle.camera}_synced.mp4"
    cache_path = output_path.with_suffix(".cache.json")
    source_stat = bundle.video.stat()
    timestamp_stat = bundle.timestamps.stat()
    cache_key = {
        "version": 1,
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "timestamps_size": timestamp_stat.st_size,
        "timestamps_mtime_ns": timestamp_stat.st_mtime_ns,
        "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        "frame_count": int(indices.size),
        "width": bundle.width,
        "height": bundle.height,
        "fps": int(fps),
        "depth_min_m": float(depth_min_m),
        "depth_max_m": float(depth_max_m),
        "shift_m": float(shift_m),
        "use_log": bool(use_log),
    }
    if output_path.is_file() and cache_path.is_file():
        try:
            if json.loads(cache_path.read_text(encoding="utf-8")) == cache_key:
                return output_path, indices
        except (OSError, ValueError):
            pass

    from cyclo_data.converter.video_sync import _ffmpeg

    ffmpeg = _ffmpeg()
    temporary = output_path.with_name(output_path.stem + ".tmp.mp4")
    temporary.unlink(missing_ok=True)
    decoder = subprocess.Popen(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(bundle.video),
            "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray16le", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    # LeRobot 0.6+ reads gray12 HEVC natively; 0.5.2 needs our backport.
    encoder = subprocess.Popen(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "gray12le",
            "-video_size", f"{bundle.width}x{bundle.height}",
            "-framerate", str(int(fps)), "-i", "pipe:0", "-an",
            "-c:v", "libx265", "-pix_fmt", "gray12le", "-tag:v", "hvc1",
            "-g", "2", "-bf", "0", "-x265-params", "lossless=1",
            "-movflags", "+faststart", str(temporary),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    frame_bytes = bundle.width * bundle.height * 2
    current_index = -1
    current_frame: bytes | None = None
    try:
        assert decoder.stdout is not None
        assert encoder.stdin is not None
        for requested_index in indices:
            requested = int(requested_index)
            while current_index < requested:
                frame = decoder.stdout.read(frame_bytes)
                if len(frame) != frame_bytes:
                    raise RuntimeError(
                        f"depth video {bundle.video} ended before frame {requested}"
                    )
                current_frame = frame
                current_index += 1
            assert current_frame is not None
            raw = np.frombuffer(current_frame, dtype="<u2").reshape(
                bundle.height, bundle.width
            )
            quantized = quantize_depth_mm(
                raw,
                depth_min_m=depth_min_m,
                depth_max_m=depth_max_m,
                shift_m=shift_m,
                use_log=use_log,
            )
            encoder.stdin.write(quantized.astype("<u2", copy=False).tobytes())
        encoder.stdin.close()
        encoder.stdin = None
        _, encoder_stderr_raw = encoder.communicate(timeout=300)
        encoder_stderr = encoder_stderr_raw.decode("utf-8", errors="replace")
        if encoder.returncode != 0:
            raise RuntimeError(
                f"LeRobot depth encoding failed for {bundle.camera}: "
                f"{encoder_stderr[-1000:]}"
            )
        os.replace(temporary, output_path)
        cache_path.write_text(json.dumps(cache_key, sort_keys=True), encoding="utf-8")
        return output_path, indices
    finally:
        if decoder.poll() is None:
            decoder.terminate()
        try:
            decoder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            decoder.kill()
        if encoder.poll() is None:
            encoder.kill()
        temporary.unlink(missing_ok=True)
