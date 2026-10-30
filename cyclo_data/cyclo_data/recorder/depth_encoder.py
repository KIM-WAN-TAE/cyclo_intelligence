# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Encode staged depth bundles and promote only byte-identical FFV1 output."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import pyarrow.parquet as pq

from cyclo_data.recorder.depth_format import (
    DEPTH_DIR_NAME,
    ENCODING_FILENAME,
    MANIFEST_FILENAME,
    RECOVERABLE_STATUSES,
    SPOOL_FILENAME,
    STATUS_FAILED,
    STATUS_NOT_REQUIRED,
    STATUS_PROMOTED,
    STATUS_RUNNING,
    STATUS_SKIPPED_LOW_DISK,
    STATUS_STAGING,
    STATUS_VERIFIED,
    TIMESTAMPS_FILENAME,
    VIDEO_FILENAME,
    DepthSpoolError,
    atomic_write_json,
    discover_bundles,
    ffv1_decode_command,
    ffv1_encode_command,
    iter_depth_spool,
    read_manifest,
)

_FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
_FFPROBE = shutil.which("ffprobe") or "ffprobe"
_FFPROBE_TIMEOUT_S = 30


@dataclass
class DepthEncodeResult:
    episode_dir: Path
    success: bool
    elapsed_sec: float
    bundles_done: list[str] = field(default_factory=list)
    bundles_failed: dict[str, str] = field(default_factory=dict)
    bundles_skipped: dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None


class _Rejected(Exception):
    """Cannot encode; record the reason, keep the evidence."""


class _Skipped(Exception):
    """Nothing to do (absent, empty, already promoted)."""


class _ProcSampler:
    """Poll /proc for a child's CPU time and peak RSS.

    ``getrusage(RUSAGE_CHILDREN)`` would be contaminated by the RGB
    transcoder's ffmpeg children in the same process. Sampling can
    undercount by up to one interval — small next to a whole encode.
    """

    def __init__(self, pid: int, interval_s: float = 0.2) -> None:
        self._pid, self._interval = int(pid), float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        try:
            self._ticks = float(os.sysconf("SC_CLK_TCK")) or 100.0
        except (AttributeError, ValueError, OSError):
            self._ticks = 100.0
        self.cpu_seconds = 0.0
        self.peak_rss_bytes = 0

    def __enter__(self) -> "_ProcSampler":
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="depth-encode-sampler")
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval)
        self._sample()

    def _sample(self) -> None:
        try:
            with open(f"/proc/{self._pid}/stat", encoding="utf-8") as handle:
                line = handle.read()
            # comm can contain spaces/parens, so split after the last ')'.
            # fields[0] is field 3 (state), so field N is fields[N - 3];
            # utime is 14, stime is 15.
            fields = line[line.rindex(")") + 2:].split()
            self.cpu_seconds = max(
                self.cpu_seconds,
                (int(fields[11]) + int(fields[12])) / self._ticks)
        except (OSError, ValueError, IndexError):
            return
        try:
            with open(f"/proc/{self._pid}/status", encoding="utf-8") as handle:
                for row in handle:
                    if row.startswith("VmHWM:"):
                        self.peak_rss_bytes = max(
                            self.peak_rss_bytes, int(row.split()[1]) * 1024)
                        break
        except (OSError, ValueError, IndexError):
            return


class DepthEncodeWorker:
    """Turn all depth bundles in an episode into verified FFV1 videos.

    A single worker bounds background CPU use regardless of how many cameras
    or segments an episode contains.

    TODO: Could consider increasing if depth uses multiple cameras / higher frame rates. Need hardware test first.
    """

    def __init__(self, logger=None, ffmpeg: Optional[str] = None,
                 ffprobe: Optional[str] = None,
                 encoder_source_commit: str = "") -> None:
        self._logger = logger
        self._ffmpeg = ffmpeg or _FFMPEG
        self._ffprobe = ffprobe or _FFPROBE
        self._commit = encoder_source_commit
        self._lock = threading.Lock()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._inflight: dict[str, Future] = {}
        self._shutdown = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(self, episode_dir: Path,
               on_complete: Optional[Callable[[DepthEncodeResult], None]] = None
               ) -> Optional[Future]:
        """Queue every depth bundle under ``episode_dir``. Idempotent."""
        episode_dir = Path(episode_dir).resolve()
        key = str(episode_dir)
        with self._lock:
            if self._shutdown:
                raise RuntimeError("DepthEncodeWorker is shut down")
            existing = self._inflight.get(key)
            if existing is not None and not existing.done():
                return existing
            self._inflight.pop(key, None)
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="depth-encode")
            future = self._pool.submit(self._run_one, episode_dir)
            self._inflight[key] = future

        def _done(fut: Future, _key=key, _cb=on_complete) -> None:
            with self._lock:
                # Only clear our own entry: a concurrent submit() may already
                # have installed a newer future.
                if self._inflight.get(_key) is fut:
                    del self._inflight[_key]
            if _cb is None:
                return
            try:
                result = fut.result()
            except Exception as exc:  # pragma: no cover - defensive
                result = DepthEncodeResult(Path(_key), False, 0.0,
                                           error=repr(exc))
            try:
                _cb(result)
            except Exception:  # pragma: no cover - callback isolation
                pass

        future.add_done_callback(_done)
        return future

    def submit_pending_recovery(
        self, workspace_root: Path,
        on_complete: Optional[Callable[[DepthEncodeResult], None]] = None,
    ) -> list[Future]:
        """Re-queue every episode whose depth manifest still has work left."""
        seen: set[str] = set()
        futures: list[Future] = []
        for manifest in self._iter_manifests(Path(workspace_root)):
            if str(read_manifest(manifest.parent)[1].get("status") or "") \
                    not in RECOVERABLE_STATUSES:
                continue
            episode = self._episode_for(manifest)
            if str(episode) in seen:
                continue
            seen.add(str(episode))
            self._info(f"depth encoder resume: queueing {episode}")
            future = self.submit(episode, on_complete=on_complete)
            if future is not None:
                futures.append(future)
        return futures

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._shutdown = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=wait)

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    @staticmethod
    def _iter_manifests(root: Path) -> Iterator[Path]:
        """Flat and archived layouts only.

        Deliberately *not* ``<full>/segments/<n>/depth/``: a bundle still
        nested under segments/ belongs to an un-archived episode, and
        encoding it would race FINISH_EPISODE moving that same spool.
        """
        for depth_root in root.glob("*/[0-9]*/depth"):
            for path in depth_root.glob(MANIFEST_FILENAME):
                yield path
            for path in depth_root.glob("*/" + MANIFEST_FILENAME):
                yield path
            for path in depth_root.glob("*/*/" + MANIFEST_FILENAME):
                yield path

    @staticmethod
    def _episode_for(manifest: Path) -> Path:
        for parent in manifest.parents:
            if parent.name == DEPTH_DIR_NAME:
                return parent.parent
        raise ValueError(f"manifest is not under {DEPTH_DIR_NAME}: {manifest}")

    @staticmethod
    def _discover(episode_dir: Path) -> list[Path]:
        root = Path(episode_dir) / DEPTH_DIR_NAME
        if not root.is_dir():
            return []
        return discover_bundles(root)

    # ------------------------------------------------------------------
    # Job
    # ------------------------------------------------------------------

    def _run_one(self, episode_dir: Path) -> DepthEncodeResult:
        # Background work must never starve the live recorder; os.nice is
        # per-thread on Linux so this renices only the encode lane.
        try:
            os.nice(10)
        except OSError:
            pass

        started = time.monotonic()
        done: list[str] = []
        failed: dict[str, str] = {}
        skipped: dict[str, str] = {}

        for bundle in self._discover(episode_dir):
            label = self._label(episode_dir, bundle)
            try:
                self._process(bundle)
            except _Skipped as exc:
                skipped[label] = str(exc)
            except _Rejected as exc:
                failed[label] = str(exc)
                self._error(f"depth {label}: rejected: {exc}")
                (bundle / ENCODING_FILENAME).unlink(missing_ok=True)
                self._patch(bundle, STATUS_FAILED, error=str(exc))
            except Exception as exc:  # noqa: BLE001
                failed[label] = repr(exc)
                self._error(f"depth {label}: {exc!r}")
                (bundle / ENCODING_FILENAME).unlink(missing_ok=True)
                self._patch(bundle, STATUS_FAILED, error=repr(exc))
            else:
                done.append(label)

        elapsed = time.monotonic() - started
        self._info(f"depth encode {episode_dir.name}: done={len(done)} "
                   f"failed={len(failed)} skipped={len(skipped)} "
                   f"in {elapsed:.1f}s")
        return DepthEncodeResult(episode_dir, not failed, elapsed,
                                 done, failed, skipped)

    @staticmethod
    def _label(episode_dir: Path, bundle: Path) -> str:
        try:
            return bundle.relative_to(episode_dir).as_posix()
        except ValueError:
            return bundle.name

    def _process(self, bundle: Path) -> None:
        manifest_path, manifest = read_manifest(bundle)
        if manifest_path is None:
            raise _Skipped("no depth manifest")

        status = str(manifest.get("status") or "")
        spool = bundle / SPOOL_FILENAME
        video = bundle / VIDEO_FILENAME

        if status == STATUS_PROMOTED:
            # A crash between promotion and cleanup leaves a stale spool.
            if spool.exists() and video.exists():
                spool.unlink(missing_ok=True)
                self._info(f"depth {bundle.name}: removed stale spool")
            raise _Skipped("already promoted")
        if status in (STATUS_NOT_REQUIRED, STATUS_SKIPPED_LOW_DISK):
            raise _Skipped(status)
        if status == STATUS_STAGING:
            # No terminal status means recording never finished; the Parquet
            # footer is likely missing and the spool may end mid-chunk.
            raise _Rejected("recording was interrupted before STOP; staging "
                            "preserved for inspection")

        width, height = int(manifest.get("width") or 0), int(manifest.get("height") or 0)
        if width <= 0 or height <= 0:
            raise _Rejected(f"invalid geometry {width}x{height}")
        frame_size = width * height * 2

        self._reject_on_recorder_error(manifest)
        timestamps = bundle / str(manifest.get("timestamps_path")
                                  or TIMESTAMPS_FILENAME)
        if not spool.exists():
            raise _Rejected(f"spool missing: {spool.name}")
        if not timestamps.exists():
            raise _Rejected(f"timestamps missing: {timestamps.name}")

        stamps = self._validate_timestamps(timestamps)
        frames = len(stamps)
        nominal_raw = manifest.get("nominal_fps")
        if nominal_raw is None or float(nominal_raw) <= 0:
            raise _Rejected("manifest has no valid nominal_fps")
        nominal = float(nominal_raw)
        fps = self._effective_fps(stamps, nominal)
        source_s = max(frames / max(fps, 1e-6), 1e-6)

        self._patch(bundle, STATUS_RUNNING)
        candidate = bundle / ENCODING_FILENAME
        candidate.unlink(missing_ok=True)

        total_t0 = time.monotonic()
        enc = self._encode(spool, candidate, frame_size, width, height, fps)
        if enc["frames"] != frames:
            raise _Rejected(f"spool yielded {enc['frames']} frame(s), "
                            f"timestamps have {frames}")

        verify_t0 = time.monotonic()
        decoded = self._verify(
            candidate, spool, frame_size, frames, width, height)
        verify_s = time.monotonic() - verify_t0
        total_s = time.monotonic() - total_t0

        timing = {
            "source_frames": frames,
            "source_duration_s": round(source_s, 6),
            "nominal_fps": nominal,
            "effective_fps": round(fps, 6),
            "encode_wall_s": round(enc["wall_s"], 6),
            "encode_cpu_s": round(enc["cpu_s"], 6),
            "encode_peak_rss_bytes": enc["peak_rss_bytes"],
            "verify_wall_s": round(verify_s, 6),
            "total_wall_s": round(total_s, 6),
            "encode_ratio": round(enc["wall_s"] / source_s, 6),
            "postprocess_ratio": round(total_s / source_s, 6),
            "spool_bytes": spool.stat().st_size,
        }
        self._patch(bundle, STATUS_VERIFIED,
                    verification={"codec": decoded["codec"],
                                  "pix_fmt": decoded["pix_fmt"],
                                  "width": decoded["width"],
                                  "height": decoded["height"],
                                  "decoded_frames": decoded["frames"],
                                  "byte_identical": True},
                    timing=timing, encoder={"command": enc["command"]})

        os.replace(candidate, video)
        size = video.stat().st_size
        output = {
            "path": VIDEO_FILENAME, "sha256": self._sha256(video),
            "bytes": size,
            "bytes_per_hour": int(size * 3600.0 / source_s) if source_s else 0,
        }
        # Delete the spool only once the record saying a verified video
        # replaced it is durable — otherwise a failed manifest write would
        # leave a bundle no retry can repair.
        if not self._patch(bundle, STATUS_PROMOTED, output=output):
            self._error(f"depth {bundle.name}: promotion record not durable; "
                        f"keeping the spool for a retry")
            return
        spool.unlink(missing_ok=True)
        self._info(
            f"depth {bundle.name}: promoted {frames} frame(s) "
            f"({size / (1024 ** 2):.1f} MiB, "
            f"{output['bytes_per_hour'] / (1024 ** 3):.3f} GiB/h, "
            f"encode {timing['encode_ratio']:.3f}x, "
            f"total {timing['postprocess_ratio']:.3f}x of recording)")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _reject_on_recorder_error(manifest: dict) -> None:
        stats = manifest.get("stats") or {}
        problems = []
        if int(stats.get("frames_dropped_queue") or 0):
            problems.append(f"{stats['frames_dropped_queue']} frame(s) dropped "
                            "on a full queue")
        if int(stats.get("frames_dropped_invalid") or 0):
            problems.append(f"{stats['frames_dropped_invalid']} invalid input "
                            "frame(s)")
        if stats.get("staging_error"):
            problems.append(f"staging error: {stats['staging_error']}")
        if stats.get("input_error"):
            problems.append(f"input error: {stats['input_error']}")
        if problems:
            raise _Rejected("recorder reported data loss, refusing to promote "
                            "an incomplete depth video: " + "; ".join(problems))

    @staticmethod
    def _validate_timestamps(path: Path) -> list[int]:
        table = pq.read_table(str(path),
                              columns=["frame_index", "header_stamp_ns"])
        indices = table.column("frame_index").to_pylist()
        stamps = table.column("header_stamp_ns").to_pylist()
        if not indices:
            raise _Rejected("timestamps table is empty")
        if indices != list(range(len(indices))):
            raise _Rejected("timestamp frame_index is not contiguous 0..N-1")
        for a, b in zip(stamps, stamps[1:]):
            if b <= a:
                raise _Rejected("publisher header stamps are not strictly "
                                "increasing")
        return [int(v) for v in stamps]

    @staticmethod
    def _effective_fps(stamps: list[int], nominal: float) -> float:
        if len(stamps) > 1:
            span = (stamps[-1] - stamps[0]) / 1e9
            if span > 0:
                fps = (len(stamps) - 1) / span
                if 1.0 <= fps <= 120.0:
                    return float(fps)
        return float(max(nominal, 1.0))

    # ------------------------------------------------------------------
    # Encode / verify
    # ------------------------------------------------------------------

    def _encode(self, spool: Path, output: Path, frame_size: int,
                width: int, height: int, fps: float) -> dict:
        command = ffv1_encode_command(self._ffmpeg, output, width, height, fps)
        self._info(f"depth encode: {' '.join(command)}")
        frames = 0
        started = time.monotonic()

        # stderr to a file, not a pipe: writing frames to stdin while a full
        # stderr pipe blocks ffmpeg would deadlock.
        with tempfile.TemporaryFile() as errfile:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=errfile)
            sampler = _ProcSampler(proc.pid)
            try:
                with sampler:
                    for frame in iter_depth_spool(spool, frame_size):
                        proc.stdin.write(frame)
                        frames += 1
                    proc.stdin.close()
                    rc = proc.wait()
            except DepthSpoolError as exc:
                proc.kill()
                proc.wait()
                output.unlink(missing_ok=True)
                raise _Rejected(f"staging spool is unusable: {exc}") from exc
            except BrokenPipeError as exc:
                rc = proc.wait()
                errfile.seek(0)
                detail = errfile.read().decode("utf-8", "replace")[-400:]
                output.unlink(missing_ok=True)
                raise _Rejected(f"ffmpeg closed its input early "
                                f"(rc={rc}): {detail}") from exc
            finally:
                if proc.stdin is not None and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except Exception:  # pragma: no cover - defensive
                        pass
            wall = time.monotonic() - started
            if rc != 0:
                errfile.seek(0)
                detail = errfile.read().decode("utf-8", "replace")[-400:]
                output.unlink(missing_ok=True)
                raise _Rejected(f"ffmpeg encode rc={rc}: {detail}")

        if not output.exists() or output.stat().st_size == 0:
            output.unlink(missing_ok=True)
            raise _Rejected("ffmpeg produced no output file")
        return {"wall_s": wall, "cpu_s": sampler.cpu_seconds,
                "peak_rss_bytes": sampler.peak_rss_bytes,
                "frames": frames, "command": command}

    def _verify(self, video: Path, spool: Path, frame_size: int,
                expected: int, width: int, height: int) -> dict:
        """Decode the whole candidate and require byte-identical frames.

        Lossless means verification is an equality check, not a statistic —
        it proves more than any MAE threshold could.
        """
        probe = self._probe(video)
        if probe["codec"] != "ffv1":
            raise _Rejected(f"expected ffv1, got {probe['codec']!r}")
        if probe["pix_fmt"] != "gray16le":
            raise _Rejected(f"expected gray16le, got {probe['pix_fmt']!r}")
        if (probe["width"], probe["height"]) != (width, height):
            raise _Rejected(
                f"expected {width}x{height}, got "
                f"{probe['width']}x{probe['height']}")

        decoded = 0
        proc = subprocess.Popen(ffv1_decode_command(self._ffmpeg, video),
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
        try:
            for frame in iter_depth_spool(spool, frame_size):
                buf = self._read_exact(proc.stdout, frame_size)
                if len(buf) < frame_size:
                    raise _Rejected(f"video decoded only {decoded} frame(s), "
                                    f"expected {expected}")
                if buf != frame:
                    raise _Rejected(f"frame {decoded} differs from the staged "
                                    "original")
                decoded += 1
            if proc.stdout.read(1):
                raise _Rejected(f"video decoded more than the staged "
                                f"{expected} frame(s)")
        except DepthSpoolError as exc:
            raise _Rejected(f"staging spool unusable during verification: "
                            f"{exc}") from exc
        finally:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()

        if decoded != expected:
            raise _Rejected(f"decoded {decoded} frame(s), expected {expected}")
        return {**probe, "frames": decoded}

    @staticmethod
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

    def _probe(self, video: Path) -> dict:
        result = subprocess.run(
            [self._ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,pix_fmt,width,height",
             "-of", "default=nw=1:nk=0", str(video)],
            capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT_S)
        if result.returncode != 0:
            raise _Rejected(f"ffprobe failed: {result.stderr.strip()}")
        fields = dict(
            line.split("=", 1) for line in result.stdout.splitlines()
            if "=" in line)
        try:
            return {"codec": fields.get("codec_name", ""),
                    "pix_fmt": fields.get("pix_fmt", ""),
                    "width": int(fields.get("width", 0)),
                    "height": int(fields.get("height", 0))}
        except ValueError as exc:
            raise _Rejected(f"unreadable ffprobe output: {fields}") from exc

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    # ------------------------------------------------------------------
    # Plumbing
    # ------------------------------------------------------------------

    def _patch(self, bundle: Path, status: str, **updates) -> bool:
        """Record ``status`` on the bundle's manifest. Returns success.

        ``create_parent=False``: an episode can be discarded mid-encode, and
        recreating its directory here would leave an orphan manifest for the
        recovery scan to re-queue forever.
        """
        manifest_path, payload = read_manifest(bundle)
        if manifest_path is None:
            manifest_path, payload = Path(bundle) / MANIFEST_FILENAME, {}
        payload.update(status=status, updated_ns=time.time_ns(),
                       encoder_source_commit=self._commit, **updates)
        try:
            atomic_write_json(manifest_path, payload, create_parent=False)
        except Exception as exc:  # noqa: BLE001
            self._error(f"depth manifest patch failed: {exc!r}")
            return False
        return True

    def _info(self, message: str) -> None:
        if self._logger is not None:
            self._logger.info(message)

    def _error(self, message: str) -> None:
        if self._logger is not None:
            self._logger.error(message)
