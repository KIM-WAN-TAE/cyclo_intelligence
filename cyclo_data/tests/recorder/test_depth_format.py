"""Depth spool, manifest, and codec command tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "cyclo_data"))

from cyclo_data.recorder import depth_format as df  # noqa: E402

FRAME_SIZE = 32 * 24 * 2


def _frames(count):
    base = np.arange(FRAME_SIZE // 2, dtype=np.uint16)
    return [(base + index).astype("<u2").tobytes() for index in range(count)]


def _write(path, frames):
    writer = df.DepthSpoolWriter(
        path, frame_size=FRAME_SIZE, frames_per_chunk=3, zstd_level=1)
    for frame in frames:
        writer.write_frame(frame)
    writer.close()
    return writer


def test_spool_round_trip_including_partial_chunk(tmp_path):
    frames = _frames(8)
    writer = _write(tmp_path / "spool", frames)

    assert list(df.iter_depth_spool(tmp_path / "spool", FRAME_SIZE)) == frames
    assert writer.chunks_written == 3
    assert writer.raw_bytes == len(frames) * FRAME_SIZE
    assert 0 < writer.compressed_bytes < writer.raw_bytes


def test_spool_rejects_wrong_frame_size_and_read_geometry(tmp_path):
    writer = df.DepthSpoolWriter(tmp_path / "spool", frame_size=FRAME_SIZE)
    with pytest.raises(df.DepthSpoolError):
        writer.write_frame(b"x")
    writer.close()

    _write(tmp_path / "valid", _frames(1))
    with pytest.raises(df.DepthSpoolError, match="geometry"):
        list(df.iter_depth_spool(tmp_path / "valid", FRAME_SIZE + 2))


@pytest.mark.parametrize("mutate", [
    lambda data: data[:-1],
    lambda data: data[:df._FILE_HEADER.size + 3],
    lambda data: data[:df._FILE_HEADER.size] + b"broken",
])
def test_truncated_or_corrupt_spool_is_rejected(tmp_path, mutate):
    source = tmp_path / "source"
    _write(source, _frames(4))
    damaged = tmp_path / "damaged"
    damaged.write_bytes(mutate(source.read_bytes()))

    with pytest.raises(df.DepthSpoolError):
        list(df.iter_depth_spool(damaged, FRAME_SIZE))


def test_manifest_write_read_and_bundle_discovery(tmp_path):
    depth_root = tmp_path / df.DEPTH_DIR_NAME
    for camera in ("head_depth", "left_wrist_depth"):
        bundle = depth_root / camera
        df.atomic_write_json(bundle / df.MANIFEST_FILENAME, {
            "camera_name": camera, "status": df.STATUS_PENDING})

    assert [path.name for path in df.discover_bundles(depth_root)] == [
        "head_depth", "left_wrist_depth"]
    assert df.read_manifest(depth_root / "head_depth")[1]["camera_name"] == \
        "head_depth"
    assert not list(depth_root.rglob("*.tmp"))


def test_manifest_can_refuse_to_recreate_a_removed_bundle(tmp_path):
    bundle = tmp_path / "gone"
    bundle.mkdir()
    bundle.rmdir()
    with pytest.raises(FileNotFoundError):
        df.atomic_write_json(
            bundle / df.MANIFEST_FILENAME, {"status": "failed"},
            create_parent=False)


def test_ffv1_commands_use_configured_geometry_rate_and_lossless_pixel_format(tmp_path):
    encode = df.ffv1_encode_command(
        "ffmpeg", tmp_path / "depth.mkv", 848, 480, 29.97)
    decode = df.ffv1_decode_command("ffmpeg", tmp_path / "depth.mkv")

    assert "ffv1" in encode
    assert "gray16le" in encode and "848x480" in encode
    assert "29.970000" in encode
    assert decode[-3:] == ["-pix_fmt", "gray16le", "-"]
