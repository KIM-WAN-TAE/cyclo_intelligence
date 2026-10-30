# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Record configured 16UC1 depth streams into lossless staging bundles."""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rclpy.callback_groups import CallbackGroup, ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from cyclo_data.recorder.depth_format import (
    DEPTH_DIR_NAME,
    MANIFEST_FILENAME,
    MANIFEST_FORMAT_VERSION,
    SPOOL_FILENAME,
    SPOOL_FORMAT_NAME,
    STATUS_FAILED,
    STATUS_NOT_REQUIRED,
    STATUS_PENDING,
    STATUS_SKIPPED_LOW_DISK,
    STATUS_STAGING,
    TIMESTAMPS_FILENAME,
    DepthSpoolWriter,
    atomic_write_json,
)

_SUB_QOS = QoSProfile(
    depth=30,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
)

_QUEUE_MAX_ENV = "CYCLO_DEPTH_RECORDER_QUEUE_MAX"
_DEFAULT_QUEUE_MAX = 64
_PARQUET_BATCH = 128
_WARN_INTERVAL_NS = 1_000_000_000
_DISK_CHECK_EVERY_FRAMES = 64
_STOP_JOIN_TIMEOUT_S = 20.0

_TIMESTAMP_SCHEMA = pa.schema([
    ("frame_index", pa.int32()),
    ("header_stamp_ns", pa.int64()),
    ("recv_ns", pa.int64()),
    ("segment_index", pa.int32()),
    ("invalid_count", pa.int32()),
])


def _resolve_queue_max() -> int:
    raw = os.environ.get(_QUEUE_MAX_ENV)
    try:
        return max(1, int(raw)) if raw is not None else _DEFAULT_QUEUE_MAX
    except ValueError:
        return _DEFAULT_QUEUE_MAX


def free_bytes(path: Path) -> int:
    try:
        return int(shutil.disk_usage(str(path)).free)
    except OSError:
        return 0


@dataclass
class _Stream:
    name: str
    topic: str
    camera_info_topic: str
    width: int
    height: int
    nominal_fps: float
    frames_per_chunk: int
    zstd_level: int
    min_free_bytes: int
    abort_free_bytes: int
    frame_size: int

    subscription: Optional[object] = None
    queue: Queue = field(default_factory=Queue)
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_requested: threading.Event = field(default_factory=threading.Event)

    bundle_dir: Optional[Path] = None
    spool_path: Optional[Path] = None
    timestamps_path: Optional[Path] = None
    manifest_path: Optional[Path] = None
    spool: Optional[DepthSpoolWriter] = None
    writer: Optional[pq.ParquetWriter] = None
    worker: Optional[threading.Thread] = None
    segment_index: int = 0
    generation: int = 0

    frames_received: int = 0
    frames_written: int = 0
    dropped_queue: int = 0
    dropped_invalid: int = 0
    staging_error: Optional[str] = None
    input_error: Optional[str] = None
    skipped_reason: Optional[str] = None
    first_header_ns: Optional[int] = None
    last_header_ns: Optional[int] = None
    first_recv_ns: Optional[int] = None
    last_recv_ns: Optional[int] = None
    timestamp_regressions: int = 0
    timestamp_gaps: int = 0
    max_gap_ns: int = 0
    invalid_total: int = 0
    max_queue_items: int = 0
    max_callback_ns: int = 0
    callback_ns: int = 0
    max_stage_ns: int = 0
    stage_ns: int = 0
    min_free_seen: int = 0
    spool_stats: dict = field(default_factory=dict)
    warn_count: int = 0
    last_warn_ns: int = 0


class DepthVideoRecorder:
    """Manage persistent subscriptions and per-episode staging per camera."""

    def __init__(self, node: Node, cameras: dict,
                 callback_group: Optional[CallbackGroup] = None) -> None:
        self._node = node
        self._cb_group = callback_group or ReentrantCallbackGroup()
        self._queue_max = _resolve_queue_max()
        self._active = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._callback_cond = threading.Condition()
        self._active_callbacks = 0
        self._streams: dict[str, _Stream] = {}
        self._build_streams(cameras)

    def start_episode(self, episode_dir: Path, segment_index: int = 0) -> None:
        with self._lifecycle_lock:
            if self._active.is_set():
                raise RuntimeError("DepthVideoRecorder already recording")
            for stream in self._streams.values():
                self._start_stream(stream, Path(episode_dir), segment_index)
            self._active.set()

    def stop_episode(self) -> dict[str, dict]:
        with self._lifecycle_lock:
            if not self._active.is_set():
                return {}
            self._active.clear()
            self._wait_for_callbacks()
            streams = list(self._streams.values())

            for stream in streams:
                stream.stop_requested.set()
                if stream.worker is not None:
                    try:
                        stream.queue.put_nowait(None)
                    except Full:
                        pass
            for stream in streams:
                if stream.worker is not None:
                    stream.worker.join(timeout=_STOP_JOIN_TIMEOUT_S)
                    if stream.worker.is_alive():
                        with stream.lock:
                            stream.staging_error = stream.staging_error or (
                                "staging worker did not exit within "
                                f"{_STOP_JOIN_TIMEOUT_S:.0f}s")
                        self._node.get_logger().error(
                            f"DepthVideoRecorder: {stream.name}: "
                            f"{stream.staging_error}")

            stats: dict[str, dict] = {}
            for stream in streams:
                self._close_writers(stream)
                status = self._terminal_status(stream)
                if stream.skipped_reason is not None:
                    status = STATUS_SKIPPED_LOW_DISK
                if status == STATUS_NOT_REQUIRED:
                    for path in (stream.spool_path, stream.timestamps_path):
                        if path is not None:
                            path.unlink(missing_ok=True)
                self._write_manifest(stream, status)
                stats[stream.name] = self._public_stats(stream, status)
                self._node.get_logger().info(
                    f"DepthVideoRecorder: {stream.name} stats "
                    f"{stats[stream.name]}")
                self._clear_episode(stream)
            return stats

    def reconfigure(self, cameras: dict) -> None:
        with self._lifecycle_lock:
            if self._active.is_set():
                raise RuntimeError("Cannot reconfigure while recording")
            self._teardown_subscriptions()
            self._build_streams(cameras)

    def close(self) -> None:
        if self._active.is_set():
            try:
                self.stop_episode()
            except Exception as exc:  # pragma: no cover
                self._node.get_logger().error(
                    f"DepthVideoRecorder.close: {exc!r}")
        self._teardown_subscriptions()

    def recording_warnings(self) -> list[str]:
        warnings = []
        for stream in self._streams.values():
            with stream.lock:
                skipped = stream.skipped_reason
                dropped_queue = stream.dropped_queue
                dropped_invalid = stream.dropped_invalid
                error = stream.staging_error
            if skipped:
                warnings.append(
                    f"{stream.name}: recording skipped — {skipped}")
            if dropped_queue:
                warnings.append(
                    f"{stream.name}: dropped {dropped_queue} frame(s) on a "
                    "full queue; depth video will not be promoted.")
            if dropped_invalid:
                warnings.append(
                    f"{stream.name}: rejected {dropped_invalid} invalid "
                    "frame(s); depth video will not be promoted.")
            if error:
                warnings.append(f"{stream.name}: staging error — {error}")
        return warnings

    def _build_streams(self, cameras: dict) -> None:
        for name, config in cameras.items():
            width = int(config["width"])
            height = int(config["height"])
            stream = _Stream(
                name=str(name),
                topic=str(config["topic"]),
                camera_info_topic=str(config["camera_info_topic"]),
                width=width,
                height=height,
                nominal_fps=float(config["nominal_fps"]),
                frames_per_chunk=int(config["frames_per_chunk"]),
                zstd_level=int(config["zstd_level"]),
                min_free_bytes=int(config["min_free_bytes"]),
                abort_free_bytes=int(config["abort_free_bytes"]),
                frame_size=width * height * 2,
                queue=Queue(maxsize=self._queue_max),
            )
            stream.subscription = self._node.create_subscription(
                Image,
                stream.topic,
                lambda msg, s=stream: self._on_frame(s, msg),
                _SUB_QOS,
                callback_group=self._cb_group,
            )
            self._streams[stream.name] = stream
            self._node.get_logger().info(
                f"DepthVideoRecorder: {stream.name} <- {stream.topic} "
                f"({width}x{height} @ {stream.nominal_fps:g} Hz) subscribed")

    def _teardown_subscriptions(self) -> None:
        for stream in self._streams.values():
            if stream.subscription is not None:
                try:
                    self._node.destroy_subscription(stream.subscription)
                except Exception:  # pragma: no cover
                    pass
        self._streams.clear()

    def _start_stream(self, stream: _Stream, episode_dir: Path,
                      segment_index: int) -> None:
        stream.queue = Queue(maxsize=self._queue_max)
        stream.stop_requested = threading.Event()
        stream.worker = None
        self._reset_state(stream)
        stream.generation += 1
        stream.segment_index = int(segment_index)

        bundle = episode_dir / DEPTH_DIR_NAME / stream.name
        stream.bundle_dir = bundle
        stream.spool_path = bundle / SPOOL_FILENAME
        stream.timestamps_path = bundle / TIMESTAMPS_FILENAME
        stream.manifest_path = bundle / MANIFEST_FILENAME
        try:
            bundle.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            stream.staging_error = f"bundle setup failed: {exc!r}"
            self._node.get_logger().error(
                f"DepthVideoRecorder: {stream.name}: {stream.staging_error}")
            return

        available = free_bytes(episode_dir)
        stream.min_free_seen = available
        if stream.min_free_bytes and available < stream.min_free_bytes:
            stream.skipped_reason = (
                f"free space {available / (1024 ** 3):.2f} GiB below required "
                f"{stream.min_free_bytes / (1024 ** 3):.2f} GiB")
            self._write_manifest(stream, STATUS_SKIPPED_LOW_DISK)
            return

        try:
            stream.spool = DepthSpoolWriter(
                stream.spool_path,
                frame_size=stream.frame_size,
                frames_per_chunk=stream.frames_per_chunk,
                zstd_level=stream.zstd_level,
            )
            stream.writer = pq.ParquetWriter(
                stream.timestamps_path, _TIMESTAMP_SCHEMA, compression="zstd")
        except Exception as exc:  # noqa: BLE001
            self._close_writers(stream)
            stream.staging_error = f"staging open failed: {exc!r}"
            self._write_manifest(stream, STATUS_FAILED)
            return

        self._write_manifest(stream, STATUS_STAGING)
        stream.worker = threading.Thread(
            target=self._staging_loop,
            args=(stream, stream.generation, stream.queue,
                  stream.stop_requested),
            name=f"depth-{stream.name}-{stream.generation}",
            daemon=True,
        )
        stream.worker.start()

    def _on_frame(self, stream: _Stream, msg: Image) -> None:
        with self._callback_cond:
            if not self._active.is_set():
                return
            self._active_callbacks += 1
        started = time.perf_counter_ns()
        try:
            if stream.spool is None:
                return
            with stream.lock:
                stream.frames_received += 1
            recv_ns = self._now_ns()
            header_ns = (int(msg.header.stamp.sec) * 1_000_000_000
                         + int(msg.header.stamp.nanosec))
            try:
                packed = self._compact_frame(stream, msg)
            except ValueError as exc:
                with stream.lock:
                    stream.dropped_invalid += 1
                    stream.input_error = stream.input_error or str(exc)
                self._warn(stream, f"{stream.name}: invalid depth frame: {exc}")
                return
            try:
                stream.queue.put_nowait((packed, header_ns, recv_ns))
            except Full:
                with stream.lock:
                    stream.dropped_queue += 1
                self._warn(stream, f"{stream.name}: depth staging queue full")
                return
            items = self._queue_size(stream.queue)
            with stream.lock:
                if items >= 0:
                    stream.max_queue_items = max(stream.max_queue_items, items)
        finally:
            elapsed = time.perf_counter_ns() - started
            with stream.lock:
                stream.callback_ns += elapsed
                stream.max_callback_ns = max(stream.max_callback_ns, elapsed)
            with self._callback_cond:
                self._active_callbacks -= 1
                if self._active_callbacks <= 0:
                    self._callback_cond.notify_all()

    @staticmethod
    def _compact_frame(stream: _Stream, msg: Image) -> bytes:
        if str(msg.encoding).upper() != "16UC1":
            raise ValueError(f"expected 16UC1, got {msg.encoding!r}")
        if (int(msg.width), int(msg.height)) != (stream.width, stream.height):
            raise ValueError(
                f"unexpected dimensions {int(msg.width)}x{int(msg.height)}, "
                f"expected {stream.width}x{stream.height}")
        step = int(msg.step)
        packed_step = stream.width * 2
        data = bytes(msg.data)
        if step < packed_step or len(data) < step * stream.height:
            raise ValueError(
                f"truncated image: step={step} len={len(data)} expected >= "
                f"{max(step, packed_step) * stream.height}")
        packed = (
            data[:stream.frame_size]
            if step == packed_step
            else b"".join(
                data[row * step:row * step + packed_step]
                for row in range(stream.height)
            )
        )
        if bool(msg.is_bigendian):
            return np.frombuffer(packed, dtype=">u2").astype("<u2").tobytes()
        return packed

    def _staging_loop(self, stream: _Stream, generation: int, queue: Queue,
                      stop_requested: threading.Event) -> None:
        rows: list[dict] = []
        index = 0
        since_disk_check = 0
        spool, writer = stream.spool, stream.writer
        gap_threshold_ns = int(2e9 / stream.nominal_fps)

        def owns() -> bool:
            return stream.generation == generation

        def flush() -> None:
            if not rows or writer is None:
                rows.clear()
                return
            writer.write_table(pa.table({
                key: pa.array([row[key] for row in rows], type=value_type)
                for key, value_type in (
                    ("frame_index", pa.int32()),
                    ("header_stamp_ns", pa.int64()),
                    ("recv_ns", pa.int64()),
                    ("segment_index", pa.int32()),
                    ("invalid_count", pa.int32()),
                )
            }, schema=_TIMESTAMP_SCHEMA))
            rows.clear()

        try:
            while owns():
                try:
                    item = queue.get(timeout=0.1)
                except Empty:
                    if stop_requested.is_set():
                        break
                    continue
                if item is None or not owns():
                    break

                packed, header_ns, recv_ns = item
                started = time.perf_counter_ns()
                invalid = int(np.count_nonzero(
                    np.frombuffer(packed, dtype="<u2") == 0))
                spool.write_frame(packed)
                rows.append({
                    "frame_index": index,
                    "header_stamp_ns": header_ns,
                    "recv_ns": recv_ns,
                    "segment_index": stream.segment_index,
                    "invalid_count": invalid,
                })
                if len(rows) >= _PARQUET_BATCH:
                    flush()
                stage_ns = time.perf_counter_ns() - started

                if not owns():
                    return
                with stream.lock:
                    previous = stream.last_header_ns
                    if stream.first_header_ns is None:
                        stream.first_header_ns = header_ns
                    if stream.first_recv_ns is None:
                        stream.first_recv_ns = recv_ns
                    stream.last_header_ns = header_ns
                    stream.last_recv_ns = recv_ns
                    if previous is not None:
                        delta = header_ns - previous
                        if delta <= 0:
                            stream.timestamp_regressions += 1
                        elif delta > gap_threshold_ns:
                            stream.timestamp_gaps += 1
                            stream.max_gap_ns = max(stream.max_gap_ns, delta)
                    stream.frames_written += 1
                    stream.invalid_total += invalid
                    stream.stage_ns += stage_ns
                    stream.max_stage_ns = max(stream.max_stage_ns, stage_ns)
                index += 1

                since_disk_check += 1
                if since_disk_check >= _DISK_CHECK_EVERY_FRAMES:
                    since_disk_check = 0
                    if not self._disk_ok(stream):
                        break
            flush()
        except Exception as exc:  # noqa: BLE001
            if not owns():
                return
            with stream.lock:
                stream.staging_error = stream.staging_error or repr(exc)
            self._node.get_logger().error(
                f"DepthVideoRecorder: {stream.name}: {exc!r}")
            try:
                flush()
            except Exception:  # pragma: no cover
                pass

    def _disk_ok(self, stream: _Stream) -> bool:
        if not stream.abort_free_bytes or stream.spool_path is None:
            return True
        available = free_bytes(stream.spool_path.parent)
        with stream.lock:
            stream.min_free_seen = (
                available if stream.min_free_seen <= 0
                else min(stream.min_free_seen, available))
        if available >= stream.abort_free_bytes:
            return True
        message = (
            f"free space {available / (1024 ** 3):.2f} GiB below abort floor "
            f"{stream.abort_free_bytes / (1024 ** 3):.2f} GiB")
        with stream.lock:
            stream.staging_error = stream.staging_error or message
        self._node.get_logger().error(
            f"DepthVideoRecorder: {stream.name}: {message}")
        return False

    @staticmethod
    def _terminal_status(stream: _Stream) -> str:
        with stream.lock:
            failed = bool(
                stream.dropped_queue or stream.dropped_invalid
                or stream.staging_error or stream.input_error)
            frames = stream.frames_written
        if failed:
            return STATUS_FAILED
        return STATUS_PENDING if frames else STATUS_NOT_REQUIRED

    def _write_manifest(self, stream: _Stream, status: str) -> None:
        if stream.manifest_path is None:
            return
        with stream.lock:
            stats = self._stats(stream)
        payload = {
            "format_version": MANIFEST_FORMAT_VERSION,
            "status": status,
            "camera_name": stream.name,
            "source_topic": stream.topic,
            "source_encoding": "16UC1",
            "source_units": "millimetres",
            "raw_invalid_sentinel": 0,
            "lossless": True,
            "camera_info_topic": stream.camera_info_topic,
            "camera_info_path": f"camera_info/{stream.name}.yaml",
            "width": stream.width,
            "height": stream.height,
            "nominal_fps": stream.nominal_fps,
            "segment_index": stream.segment_index,
            "staging": {
                "format": SPOOL_FORMAT_NAME,
                "path": SPOOL_FILENAME,
                "frames_per_chunk": stream.frames_per_chunk,
                "zstd_level": stream.zstd_level,
                "queue_max": self._queue_max,
            },
            "timestamps_path": TIMESTAMPS_FILENAME,
            "stats": stats,
            "updated_ns": time.time_ns(),
        }
        try:
            atomic_write_json(stream.manifest_path, payload)
        except Exception as exc:  # noqa: BLE001
            self._node.get_logger().error(
                f"DepthVideoRecorder: {stream.name}: manifest write failed: "
                f"{exc!r}")

    def _stats(self, stream: _Stream) -> dict:
        span = (
            max(0, stream.last_header_ns - stream.first_header_ns)
            if stream.first_header_ns is not None
            and stream.last_header_ns is not None
            else 0
        )
        spool = (
            {
                "spool_chunks": stream.spool.chunks_written,
                "spool_raw_bytes": stream.spool.raw_bytes,
                "spool_compressed_bytes": stream.spool.compressed_bytes,
            }
            if stream.spool is not None
            else stream.spool_stats or {
                "spool_chunks": 0,
                "spool_raw_bytes": 0,
                "spool_compressed_bytes": 0,
            }
        )
        return {
            "frames_received": stream.frames_received,
            "frames_written": stream.frames_written,
            "frames_dropped_queue": stream.dropped_queue,
            "frames_dropped_invalid": stream.dropped_invalid,
            "staging_error": stream.staging_error,
            "input_error": stream.input_error,
            "skipped_reason": stream.skipped_reason,
            "first_header_stamp_ns": stream.first_header_ns,
            "last_header_stamp_ns": stream.last_header_ns,
            "first_recv_ns": stream.first_recv_ns,
            "last_recv_ns": stream.last_recv_ns,
            "source_span_ns": span,
            "timestamp_regressions": stream.timestamp_regressions,
            "timestamp_gaps": stream.timestamp_gaps,
            "max_timestamp_gap_ns": stream.max_gap_ns,
            "invalid_pixels_total": stream.invalid_total,
            "max_queue_items": stream.max_queue_items,
            "queue_max": self._queue_max,
            "callback_wall_ns": stream.callback_ns,
            "max_callback_wall_ns": stream.max_callback_ns,
            "stage_wall_ns": stream.stage_ns,
            "max_stage_wall_ns": stream.max_stage_ns,
            "min_free_bytes_seen": stream.min_free_seen,
            **spool,
        }

    def _public_stats(self, stream: _Stream, status: str) -> dict:
        with stream.lock:
            stats = self._stats(stream)
        stats.update(
            status=status,
            topic=stream.topic,
            segment_index=stream.segment_index,
        )
        return stats

    def _now_ns(self) -> int:
        try:
            return int(self._node.get_clock().now().nanoseconds)
        except Exception:  # noqa: BLE001
            return time.time_ns()

    @staticmethod
    def _queue_size(queue: Queue) -> int:
        try:
            return int(queue.qsize())
        except (AttributeError, NotImplementedError):
            return -1

    def _warn(self, stream: _Stream, message: str) -> None:
        now = time.monotonic_ns()
        with stream.lock:
            stream.warn_count += 1
            if now - stream.last_warn_ns < _WARN_INTERVAL_NS:
                return
            stream.last_warn_ns = now
        self._node.get_logger().warning(message)

    def _wait_for_callbacks(self) -> None:
        with self._callback_cond:
            while self._active_callbacks > 0:
                self._callback_cond.wait(timeout=0.1)

    def _close_writers(self, stream: _Stream) -> None:
        if stream.spool is not None:
            try:
                stream.spool.close()
            except Exception as exc:  # noqa: BLE001
                with stream.lock:
                    stream.staging_error = stream.staging_error or (
                        f"spool close: {exc!r}")
            with stream.lock:
                stream.spool_stats = {
                    "spool_chunks": stream.spool.chunks_written,
                    "spool_raw_bytes": stream.spool.raw_bytes,
                    "spool_compressed_bytes": stream.spool.compressed_bytes,
                }
            stream.spool = None
        if stream.writer is not None:
            try:
                stream.writer.close()
            except Exception as exc:  # noqa: BLE001
                with stream.lock:
                    stream.staging_error = stream.staging_error or (
                        f"parquet close: {exc!r}")
            stream.writer = None

    @staticmethod
    def _reset_state(stream: _Stream) -> None:
        with stream.lock:
            stream.frames_received = stream.frames_written = 0
            stream.dropped_queue = stream.dropped_invalid = 0
            stream.staging_error = stream.input_error = None
            stream.skipped_reason = None
            stream.first_header_ns = stream.last_header_ns = None
            stream.first_recv_ns = stream.last_recv_ns = None
            stream.timestamp_regressions = 0
            stream.timestamp_gaps = 0
            stream.max_gap_ns = 0
            stream.invalid_total = 0
            stream.max_queue_items = 0
            stream.callback_ns = stream.max_callback_ns = 0
            stream.stage_ns = stream.max_stage_ns = 0
            stream.min_free_seen = 0
            stream.spool_stats = {}
            stream.warn_count = stream.last_warn_ns = 0

    @staticmethod
    def _clear_episode(stream: _Stream) -> None:
        stream.worker = None
        stream.spool = None
        stream.writer = None
        stream.bundle_dir = None
        stream.spool_path = None
        stream.timestamps_path = None
        stream.manifest_path = None
