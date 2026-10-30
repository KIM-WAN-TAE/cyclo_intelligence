# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""On-disk format shared by the lossless depth recorder and encoder.

Each camera has its own bundle containing a transient Zstd spool, timestamps,
a manifest, and the verified FFV1 video.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path
from typing import Iterator, Optional

import zstandard as zstd

# ---------------------------------------------------------------------------
# Episode layout
# ---------------------------------------------------------------------------

DEPTH_DIR_NAME = "depth"
SPOOL_FILENAME = "depth.spool.zst.tmp"
TIMESTAMPS_FILENAME = "timestamps.parquet"
MANIFEST_FILENAME = "manifest.json"
ENCODING_FILENAME = "encoding.mkv"
VIDEO_FILENAME = "depth.mkv"

MANIFEST_FORMAT_VERSION = "cyclo_depth_ffv1_v1"

STATUS_STAGING = "staging"          # recording in progress
STATUS_PENDING = "pending"          # staged cleanly, awaiting encode
STATUS_RUNNING = "running"          # encoder working
STATUS_VERIFIED = "verified"        # decoded output matches the spool
STATUS_PROMOTED = "promoted"        # video is final, spool removed
STATUS_FAILED = "failed"            # evidence kept, will not be promoted
STATUS_NOT_REQUIRED = "not_required"        # no frames
STATUS_SKIPPED_LOW_DISK = "skipped_low_disk"

# Statuses the startup recovery scan resubmits.
RECOVERABLE_STATUSES = (
    STATUS_STAGING, STATUS_PENDING, STATUS_RUNNING, STATUS_VERIFIED,
    STATUS_FAILED,
)

# Everything belonging to one episode's depth bundle. The spool is first
# because it is the only irreplaceable input.
BUNDLE_FILENAMES = (
    SPOOL_FILENAME, TIMESTAMPS_FILENAME, MANIFEST_FILENAME, VIDEO_FILENAME,
)


# Bundle discovery
# ---------------------------------------------------------------------------

def discover_bundles(depth_root: Path) -> list[Path]:
    """Return camera bundle directories below an episode depth root."""
    root = Path(depth_root)
    if not root.is_dir():
        return []
    bundles = [root] if (root / MANIFEST_FILENAME).exists() else []
    bundles.extend(path.parent for path in root.rglob(MANIFEST_FILENAME)
                   if path.parent != root)
    return sorted(set(bundles))


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------

PIX_FMT = "gray16le"

# Archival FFV1 with independent slice CRCs and intra-only frames.
FFV1_ARGS = (
    "-c:v", "ffv1", "-level", "3", "-pix_fmt", PIX_FMT,
    "-slices", "16", "-slicecrc", "1", "-coder", "1", "-context", "1",
    "-g", "1",
)


def ffv1_encode_command(ffmpeg: str, output: Path, width: int, height: int,
                        fps: float) -> list[str]:
    """ffmpeg argv: raw gray16le on stdin -> FFV1 in Matroska."""
    return [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", PIX_FMT,
        "-video_size", f"{width}x{height}", "-framerate", f"{fps:.6f}",
        "-i", "pipe:0", "-an", *FFV1_ARGS, str(output),
    ]


def ffv1_decode_command(ffmpeg: str, source: Path) -> list[str]:
    """ffmpeg argv: decode back to raw gray16le on stdout."""
    return [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-f", "rawvideo", "-pix_fmt", PIX_FMT, "-",
    ]


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, payload: dict, *,
                      create_parent: bool = True) -> None:
    """Write JSON via sibling tmp + fsync + rename + parent-dir fsync.

    The manifest status is the durable gate deciding whether the spool may
    be deleted, so the rename has to reach disk too — fsyncing only the file
    contents can leave an older status visible after a power cut.

    ``create_parent=False`` refuses to recreate a directory removed
    underneath us (a discarded episode), so a late writer cannot resurrect
    an orphan manifest for the recovery scan to find.
    """
    path = Path(path)
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.parent.is_dir():
        raise FileNotFoundError(f"manifest directory is gone: {path.parent}")

    tmp = path.with_name(path.name + ".tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(data + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)

    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def read_manifest(bundle_dir: Path) -> tuple[Optional[Path], dict]:
    """``(path, payload)`` for a depth bundle; ``(path, {})`` if unparseable."""
    candidate = Path(bundle_dir) / MANIFEST_FILENAME
    if not candidate.exists():
        return None, {}
    try:
        with open(candidate, encoding="utf-8") as handle:
            return candidate, json.load(handle) or {}
    except Exception:
        return candidate, {}


# ---------------------------------------------------------------------------
# Staging spool
# ---------------------------------------------------------------------------

SPOOL_MAGIC = b"CYDEPTH1"
SPOOL_VERSION = 1
SPOOL_FORMAT_NAME = "cyclo_depth_zstd_chunks_v1"

_FILE_HEADER = struct.Struct("<8sI")
_CHUNK_MAGIC = b"DCHK"
# magic, frame_count, raw_size, compressed_size, crc32(raw payload)
_CHUNK_HEADER = struct.Struct("<4sIIII")

_MAX_FRAMES_PER_CHUNK = 1024
_MAX_FRAME_SIZE = 64 * 1024 * 1024


class DepthSpoolError(Exception):
    """The spool is not a valid, complete staging stream."""


class DepthSpoolTruncated(DepthSpoolError):
    """The spool ends mid-chunk — typically a crash during recording."""


class DepthSpoolWriter:
    """Append raw frames; emit independently recoverable Zstd chunks.

    Frames buffer until ``frames_per_chunk`` arrive, then compress into one
    chunk carrying both Zstd's own checksum and an explicit CRC32 over the
    *decompressed* bytes — the latter is what proves a reader reconstructed
    the original data, not merely that decompression did not error.
    """

    def __init__(self, path: Path, *, frame_size: int,
                 frames_per_chunk: int = 8, zstd_level: int = 3) -> None:
        if not 0 < frame_size <= _MAX_FRAME_SIZE:
            raise ValueError(f"invalid frame_size {frame_size}")
        if not 1 <= frames_per_chunk <= _MAX_FRAMES_PER_CHUNK:
            raise ValueError(f"invalid frames_per_chunk {frames_per_chunk}")

        self._path = Path(path)
        self._frame_size = int(frame_size)
        self._frames_per_chunk = int(frames_per_chunk)
        self._compressor = zstd.ZstdCompressor(level=int(zstd_level),
                                               write_checksum=True)
        self._pending: list[bytes] = []
        self._closed = False

        self.frames_written = 0
        self.chunks_written = 0
        self.raw_bytes = 0
        self.compressed_bytes = 0

        self._fd = os.open(
            self._path,
            os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_CLOEXEC", 0),
            0o644,
        )
        try:
            self._write_all(_FILE_HEADER.pack(SPOOL_MAGIC, SPOOL_VERSION))
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

    @property
    def path(self) -> Path:
        return self._path

    def write_frame(self, frame: bytes) -> None:
        if self._closed:
            raise DepthSpoolError("write_frame on a closed spool")
        if len(frame) != self._frame_size:
            raise DepthSpoolError(
                f"frame is {len(frame)} bytes, expected {self._frame_size}")
        self._pending.append(frame)
        self.frames_written += 1
        if len(self._pending) >= self._frames_per_chunk:
            self._flush_chunk()

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._pending:
                self._flush_chunk()
        finally:
            self._closed = True
            fd, self._fd = self._fd, -1
            if fd >= 0:
                try:
                    os.fsync(fd)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _flush_chunk(self) -> None:
        frames, self._pending = self._pending, []
        raw = b"".join(frames)
        compressed = self._compressor.compress(raw)
        self._write_all(
            _CHUNK_HEADER.pack(_CHUNK_MAGIC, len(frames), len(raw),
                               len(compressed), zlib.crc32(raw) & 0xFFFFFFFF)
            + compressed
        )
        self.chunks_written += 1
        self.raw_bytes += len(raw)
        self.compressed_bytes += len(compressed)

    def _write_all(self, data: bytes) -> None:
        view = memoryview(data)
        total = 0
        while total < len(view):
            written = os.write(self._fd, view[total:])
            if written <= 0:
                raise OSError("os.write returned 0 bytes")
            total += written


def _read_exact(handle, size: int) -> bytes:
    parts: list[bytes] = []
    remaining = size
    while remaining > 0:
        block = handle.read(remaining)
        if not block:
            break
        parts.append(block)
        remaining -= len(block)
    return b"".join(parts)


def iter_depth_spool(path: Path, frame_size: int) -> Iterator[bytes]:
    """Yield each staged frame as exactly ``frame_size`` packed bytes.

    Rejects rather than repairs: bad magic or version, truncated header or
    payload, impossible geometry, size mismatch, or CRC mismatch. The
    encoder must never build a video from partially reconstructed depth.
    """
    frame_size = int(frame_size)
    if not 0 < frame_size <= _MAX_FRAME_SIZE:
        raise DepthSpoolError(f"invalid frame_size {frame_size}")

    decompressor = zstd.ZstdDecompressor()
    with open(path, "rb") as handle:
        header = _read_exact(handle, _FILE_HEADER.size)
        if len(header) < _FILE_HEADER.size:
            raise DepthSpoolTruncated("spool shorter than its file header")
        magic, version = _FILE_HEADER.unpack(header)
        if magic != SPOOL_MAGIC:
            raise DepthSpoolError(f"bad spool magic {magic!r}")
        if version != SPOOL_VERSION:
            raise DepthSpoolError(f"unsupported spool version {version}")

        while True:
            head = _read_exact(handle, _CHUNK_HEADER.size)
            if not head:
                return
            if len(head) < _CHUNK_HEADER.size:
                raise DepthSpoolTruncated("spool ends inside a chunk header")
            chunk_magic, count, raw_size, comp_size, crc = \
                _CHUNK_HEADER.unpack(head)

            if chunk_magic != _CHUNK_MAGIC:
                raise DepthSpoolError(f"bad chunk magic {chunk_magic!r}")
            if not 1 <= count <= _MAX_FRAMES_PER_CHUNK:
                raise DepthSpoolError(f"impossible frame_count {count}")
            if raw_size != count * frame_size:
                raise DepthSpoolError(
                    f"chunk geometry mismatch: raw_size={raw_size} "
                    f"count={count} frame_size={frame_size}")
            # Zstd's worst case expands only slightly; beyond that the length
            # field is corrupt, so refuse to allocate for it.
            if not 0 < comp_size <= raw_size * 2 + 4096:
                raise DepthSpoolError(
                    f"implausible compressed_size {comp_size}")

            payload = _read_exact(handle, comp_size)
            if len(payload) < comp_size:
                raise DepthSpoolTruncated("spool ends inside a chunk payload")
            try:
                raw = decompressor.decompress(payload, max_output_size=raw_size)
            except zstd.ZstdError as exc:
                raise DepthSpoolError(f"chunk decompression failed: {exc}") from exc
            if len(raw) != raw_size:
                raise DepthSpoolError(
                    f"decompressed {len(raw)} bytes, expected {raw_size}")
            if zlib.crc32(raw) & 0xFFFFFFFF != crc:
                raise DepthSpoolError("chunk CRC32 mismatch")

            for index in range(count):
                offset = index * frame_size
                yield raw[offset:offset + frame_size]
