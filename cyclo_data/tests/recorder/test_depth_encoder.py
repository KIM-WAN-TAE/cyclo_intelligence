"""Focused tests for FFV1 encoding, validation, and bundle discovery."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "cyclo_data"))

from cyclo_data.recorder.depth_encoder import (  # noqa: E402
    DepthEncodeWorker,
    _Rejected,
)

from cyclo_data.recorder import depth_format as df  # noqa: E402

requires_codec = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe unavailable",
)


def _frames(width, height, count):
    base = np.arange(width * height, dtype=np.uint16)
    return [((base + index * 17) % 65535).astype("<u2").tobytes()
            for index in range(count)]


def _bundle(path: Path, *, width=64, height=48, fps=23.5, count=4,
            status=df.STATUS_PENDING, stats=None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    frames = _frames(width, height, count)
    writer = df.DepthSpoolWriter(
        path / df.SPOOL_FILENAME, frame_size=width * height * 2,
        frames_per_chunk=2, zstd_level=1)
    for frame in frames:
        writer.write_frame(frame)
    writer.close()

    stamps = [1_000_000_000 + int(index * 1e9 / fps) for index in range(count)]
    pq.write_table(pa.table({
        "frame_index": pa.array(range(count), type=pa.int32()),
        "header_stamp_ns": pa.array(stamps, type=pa.int64()),
        "recv_ns": pa.array(stamps, type=pa.int64()),
        "segment_index": pa.array([0] * count, type=pa.int32()),
        "invalid_count": pa.array([0] * count, type=pa.int32()),
    }), path / df.TIMESTAMPS_FILENAME)
    df.atomic_write_json(path / df.MANIFEST_FILENAME, {
        "format_version": df.MANIFEST_FORMAT_VERSION,
        "status": status,
        "camera_name": path.name,
        "width": width,
        "height": height,
        "nominal_fps": fps,
        "timestamps_path": df.TIMESTAMPS_FILENAME,
        "stats": {"frames_written": count, **(stats or {})},
    })
    return path


@requires_codec
def test_configured_geometry_and_rate_round_trip_losslessly(tmp_path):
    bundle = _bundle(tmp_path / "depth" / "left_wrist_depth",
                     width=64, height=48, fps=23.5, count=5)
    source = list(df.iter_depth_spool(bundle / df.SPOOL_FILENAME, 64 * 48 * 2))

    DepthEncodeWorker()._process(bundle)

    manifest = df.read_manifest(bundle)[1]
    assert manifest["status"] == df.STATUS_PROMOTED
    assert manifest["verification"] == {
        "codec": "ffv1",
        "pix_fmt": "gray16le",
        "width": 64,
        "height": 48,
        "decoded_frames": 5,
        "byte_identical": True,
    }
    assert manifest["timing"]["nominal_fps"] == 23.5
    assert (bundle / df.VIDEO_FILENAME).exists()
    assert not (bundle / df.SPOOL_FILENAME).exists()
    assert source


def test_discovers_any_camera_and_segment_count(tmp_path):
    episode = tmp_path / "4"
    expected = []
    for segment in range(3):
        for camera in ("head_depth", "right_wrist_depth"):
            expected.append(_bundle(
                episode / df.DEPTH_DIR_NAME / f"4_{segment}" / camera,
                count=1))

    assert DepthEncodeWorker._discover(episode) == sorted(expected)


def test_recovery_submits_each_episode_once_and_ignores_unarchived_segments(tmp_path):
    workspace = tmp_path
    episode = workspace / "Task_demo" / "0"
    _bundle(episode / df.DEPTH_DIR_NAME / "head_depth", count=1)
    _bundle(episode / df.DEPTH_DIR_NAME / "left_wrist_depth", count=1)
    _bundle(episode / "segments" / "2" / df.DEPTH_DIR_NAME / "head_depth",
            count=1)

    submitted = []
    worker = DepthEncodeWorker()
    worker.submit = lambda path, on_complete=None: submitted.append(path) or object()
    worker.submit_pending_recovery(workspace)

    assert submitted == [episode.resolve()]


@pytest.mark.parametrize("stats, match", [
    ({"frames_dropped_queue": 1}, "full queue"),
    ({"frames_dropped_invalid": 1}, "invalid input"),
    ({"staging_error": "disk"}, "staging error"),
])
def test_recorder_data_loss_blocks_promotion(tmp_path, stats, match):
    bundle = _bundle(tmp_path / "depth" / "head_depth", stats=stats)
    with pytest.raises(_Rejected, match=match):
        DepthEncodeWorker()._process(bundle)
    assert (bundle / df.SPOOL_FILENAME).exists()
    assert not (bundle / df.VIDEO_FILENAME).exists()


def test_manifest_must_supply_geometry_and_rate(tmp_path):
    bundle = _bundle(tmp_path / "depth" / "head_depth")
    manifest_path, manifest = df.read_manifest(bundle)
    manifest.pop("nominal_fps")
    df.atomic_write_json(manifest_path, manifest)

    with pytest.raises(_Rejected, match="nominal_fps"):
        DepthEncodeWorker()._process(bundle)


def test_timestamp_indices_and_stamps_are_validated(tmp_path):
    bundle = _bundle(tmp_path / "depth" / "head_depth", count=3)
    table = pq.read_table(bundle / df.TIMESTAMPS_FILENAME).to_pydict()
    table["frame_index"] = [0, 2, 3]
    pq.write_table(pa.table(table), bundle / df.TIMESTAMPS_FILENAME)
    with pytest.raises(_Rejected, match="contiguous"):
        DepthEncodeWorker()._process(bundle)

    bundle = _bundle(tmp_path / "depth" / "left_wrist_depth", count=3)
    table = pq.read_table(bundle / df.TIMESTAMPS_FILENAME).to_pydict()
    table["header_stamp_ns"] = [1, 2, 2]
    pq.write_table(pa.table(table), bundle / df.TIMESTAMPS_FILENAME)
    with pytest.raises(_Rejected, match="strictly increasing"):
        DepthEncodeWorker()._process(bundle)


def test_run_reports_per_camera_outcomes(tmp_path, monkeypatch):
    episode = tmp_path / "0"
    good = _bundle(episode / df.DEPTH_DIR_NAME / "head_depth", count=1)
    bad = _bundle(episode / df.DEPTH_DIR_NAME / "right_wrist_depth", count=1)
    worker = DepthEncodeWorker()

    def process(bundle):
        if bundle == bad:
            raise _Rejected("bad camera")

    monkeypatch.setattr(worker, "_process", process)
    result = worker._run_one(episode)

    assert result.success is False
    assert result.bundles_done == ["depth/head_depth"]
    assert result.bundles_failed == {"depth/right_wrist_depth": "bad camera"}
    assert df.read_manifest(good)[1]["status"] == df.STATUS_PENDING
    assert df.read_manifest(bad)[1]["status"] == df.STATUS_FAILED
