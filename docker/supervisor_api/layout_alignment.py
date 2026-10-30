#!/usr/bin/env python3
#
# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read-only live/reference workspace-alignment API.

This module deliberately has no ROS publisher, RobotClient, policy-service, or
bag-play dependency.  It reads one selected allow-listed MP4 frame and one
allow-listed web_video_server snapshot, then computes camera/table/foam-board
alignment.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel


router = APIRouter(prefix="/layout", tags=["layout-alignment"])

REFERENCE_ID = "task_000388_ep1_seg4_head_v1"
FIVE_PART_REFERENCE_ID = "task_700013_ep1_seg0_head_v1"
HEAD_TOPIC = "/camera_head/camera_head/color/image_raw"
REFERENCE_VIDEO_SHA256 = (
    "8673a04fc77656d890c81bc3afa359fd3837abc4a0e8b7c7d6afb3737c0c5b9e"
)
FIVE_PART_REFERENCE_VIDEO_SHA256 = (
    "0ef86e35268bdfadc425271e584531a4c61f0d1d3b236735a289816dec22cec7"
)
REFERENCE_MANIFEST_NAME = "manifest.json"
BUNDLED_REFERENCE_ROOT = Path(__file__).resolve().with_name("layout_reference_models")
REFERENCE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class ReferenceSpec:
    reference_id: str
    model_name: str
    task: str
    episode: int
    segment: str
    camera: str
    topic: str
    video_relative_path: str
    video_sha256: str
    frame_time_s: float
    width: int
    height: int
    anchor_roi: tuple[int, int, int, int]
    # Human-facing distance estimate only. Gate thresholds remain in pixels.
    # 0.20 cm/px is derived from the approximately 0.76 m tabletop working
    # distance and the recorded head-camera focal length of about 387 px.
    vertical_cm_per_px: float
    package_path: Optional[str] = None


REFERENCE_SPECS: Dict[str, ReferenceSpec] = {
    REFERENCE_ID: ReferenceSpec(
        reference_id=REFERENCE_ID,
        model_name="OMX single-part model",
        task="Task_000388_OMX_Insert_F2_Intern_MCAP",
        episode=1,
        segment="1_4",
        camera="head",
        topic=HEAD_TOPIC,
        video_relative_path=(
            "rosbag2/Task_000388_OMX_Insert_F2_Intern_MCAP/1/"
            "videos/1_4/cam_head.mp4"
        ),
        video_sha256=REFERENCE_VIDEO_SHA256,
        frame_time_s=18.0,
        width=640,
        height=480,
        anchor_roi=(455, 210, 640, 420),
        vertical_cm_per_px=0.20,
        package_path=str(BUNDLED_REFERENCE_ROOT / REFERENCE_ID),
    ),
    FIVE_PART_REFERENCE_ID: ReferenceSpec(
        reference_id=FIVE_PART_REFERENCE_ID,
        model_name="OMX five-part model",
        task="Task_700013_OMX_Insert_F2_Intern_MCAP",
        episode=1,
        segment="1_0",
        camera="head",
        topic=HEAD_TOPIC,
        video_relative_path=(
            "rosbag2/Task_700013_OMX_Insert_F2_Intern_MCAP/1/"
            "videos/1_0/cam_head.mp4"
        ),
        video_sha256=FIVE_PART_REFERENCE_VIDEO_SHA256,
        frame_time_s=1.0,
        width=640,
        height=480,
        anchor_roi=(455, 210, 640, 420),
        vertical_cm_per_px=0.20,
        package_path=str(BUNDLED_REFERENCE_ROOT / FIVE_PART_REFERENCE_ID),
    ),
}
_reference_specs_lock = threading.RLock()


class AlignmentStartRequest(BaseModel):
    reference_id: str = REFERENCE_ID


class ReferenceRegisterRequest(BaseModel):
    package_path: str


class AlignmentSampleRequest(BaseModel):
    # Retained for compatibility with an older UI. Geometry-only alignment no
    # longer requires or consumes an object-confirmation checkbox.
    scene_confirmed: Optional[bool] = None


class AlignmentStopRequest(BaseModel):
    session_id: str


@dataclass
class AlignmentSession:
    session_id: str
    reference_id: str
    created_monotonic: float
    stable_count: int = 0
    last_result: Optional[dict] = None
    receipt: Optional[dict] = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _workspace_root() -> Path:
    return Path(os.environ.get("CYCLO_LAYOUT_WORKSPACE_ROOT", "/workspace"))


def _video_path(spec: ReferenceSpec) -> Path:
    return _workspace_root() / spec.video_relative_path


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _reference_package_roots() -> tuple[Path, ...]:
    configured = os.environ.get("CYCLO_LAYOUT_REFERENCE_ROOTS", "").strip()
    if configured:
        candidates = [Path(item) for item in configured.split(os.pathsep) if item]
    else:
        candidates = [
            BUNDLED_REFERENCE_ROOT,
            _workspace_root() / "layout_references",
        ]
    return tuple(candidate.resolve(strict=False) for candidate in candidates)


def _resolve_reference_package(package_path: str) -> Path:
    if not isinstance(package_path, str) or not package_path.strip():
        raise ValueError("reference model package path is required")
    if "\x00" in package_path:
        raise ValueError("reference model package path contains an invalid character")
    candidate = Path(package_path.strip())
    if not candidate.is_absolute():
        raise ValueError("reference model package path must be absolute")
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(f"reference model package is unavailable: {candidate}") from exc
    if not resolved.is_dir():
        raise ValueError(f"reference model package is not a directory: {candidate}")
    if not any(_is_relative_to(resolved, root) for root in _reference_package_roots()):
        roots = ", ".join(str(root) for root in _reference_package_roots())
        raise ValueError(f"reference model package must be under: {roots}")
    return resolved


def _read_reference_manifest(package_path: str) -> ReferenceSpec:
    package_dir = _resolve_reference_package(package_path)
    manifest_path = package_dir / REFERENCE_MANIFEST_NAME
    try:
        if manifest_path.stat().st_size > 64 * 1024:
            raise ValueError("reference manifest exceeds 64 KiB")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"reference manifest is missing: {manifest_path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"reference manifest is not valid JSON: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("reference manifest root must be an object")

    required_fields = {
        "schema_version",
        "reference_id",
        "model_name",
        "task",
        "episode",
        "segment",
        "camera",
        "topic",
        "video_relative_path",
        "video_sha256",
        "frame_time_s",
        "width",
        "height",
        "anchor_roi",
        "vertical_cm_per_px",
    }
    missing = sorted(required_fields - set(manifest))
    unknown = sorted(set(manifest) - required_fields)
    if missing:
        raise ValueError(f"reference manifest is missing fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"reference manifest has unknown fields: {', '.join(unknown)}")
    if manifest["schema_version"] != 1:
        raise ValueError("reference manifest schema_version must be 1")

    def required_text(name: str, max_length: int = 255) -> str:
        value = manifest[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"reference manifest {name} must be non-empty text")
        value = value.strip()
        if len(value) > max_length:
            raise ValueError(f"reference manifest {name} is too long")
        return value

    reference_id = required_text("reference_id", 128)
    if not REFERENCE_ID_PATTERN.fullmatch(reference_id):
        raise ValueError("reference manifest reference_id has invalid characters")
    model_name = required_text("model_name")
    task = required_text("task")
    segment = required_text("segment", 64)
    camera = required_text("camera", 32)
    topic = required_text("topic")
    video_relative_path = required_text("video_relative_path", 1024)
    video_sha256 = required_text("video_sha256", 64).lower()

    if camera != "head" or topic != HEAD_TOPIC:
        raise ValueError("reference manifest must use the fixed head-camera topic")
    if not re.fullmatch(r"[0-9a-f]{64}", video_sha256):
        raise ValueError("reference manifest video_sha256 must be 64 lowercase hex digits")
    relative_video = Path(video_relative_path)
    if relative_video.is_absolute() or ".." in relative_video.parts:
        raise ValueError("reference manifest video_relative_path must stay under /workspace")
    workspace = _workspace_root().resolve(strict=False)
    try:
        resolved_video = (workspace / relative_video).resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(f"reference video is unavailable: {workspace / relative_video}") from exc
    if not resolved_video.is_file() or not _is_relative_to(resolved_video, workspace):
        raise ValueError("reference video must be a file under /workspace")

    integer_fields = ("episode", "width", "height")
    for name in integer_fields:
        value = manifest[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reference manifest {name} must be an integer")
    if manifest["episode"] < 0:
        raise ValueError("reference manifest episode must be non-negative")
    if (manifest["width"], manifest["height"]) != (640, 480):
        raise ValueError("reference manifest frame must be exactly 640x480")

    numeric_fields = ("frame_time_s", "vertical_cm_per_px")
    for name in numeric_fields:
        value = manifest[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"reference manifest {name} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"reference manifest {name} must be finite")
    if float(manifest["frame_time_s"]) < 0:
        raise ValueError("reference manifest frame_time_s must be non-negative")
    vertical_cm_per_px = float(manifest["vertical_cm_per_px"])
    if not 0 < vertical_cm_per_px <= 10:
        raise ValueError("reference manifest vertical_cm_per_px must be in (0, 10]")

    anchor_roi = manifest["anchor_roi"]
    if (
        not isinstance(anchor_roi, list)
        or len(anchor_roi) != 4
        or any(isinstance(value, bool) or not isinstance(value, int) for value in anchor_roi)
    ):
        raise ValueError("reference manifest anchor_roi must contain four integers")
    x0, y0, x1, y1 = anchor_roi
    if not (0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480):
        raise ValueError("reference manifest anchor_roi is outside the 640x480 frame")

    return ReferenceSpec(
        reference_id=reference_id,
        model_name=model_name,
        task=task,
        episode=manifest["episode"],
        segment=segment,
        camera=camera,
        topic=topic,
        video_relative_path=relative_video.as_posix(),
        video_sha256=video_sha256,
        frame_time_s=float(manifest["frame_time_s"]),
        width=manifest["width"],
        height=manifest["height"],
        anchor_roi=(x0, y0, x1, y1),
        vertical_cm_per_px=vertical_cm_per_px,
        package_path=str(package_dir),
    )


def _same_reference_contract(first: ReferenceSpec, second: ReferenceSpec) -> bool:
    first_contract = dict(vars(first))
    second_contract = dict(vars(second))
    first_contract.pop("package_path", None)
    second_contract.pop("package_path", None)
    return first_contract == second_contract


def _get_reference_spec(reference_id: str) -> Optional[ReferenceSpec]:
    with _reference_specs_lock:
        return REFERENCE_SPECS.get(reference_id)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_reference_cache: dict[str, tuple[tuple[int, int], np.ndarray]] = {}
_reference_cache_lock = threading.Lock()


def _load_reference(spec: ReferenceSpec) -> np.ndarray:
    path = _video_path(spec)
    try:
        stat = path.stat()
    except FileNotFoundError as exc:
        raise RuntimeError(f"reference video is missing: {path}") from exc
    signature = (stat.st_size, stat.st_mtime_ns)

    with _reference_cache_lock:
        cached = _reference_cache.get(spec.reference_id)
        if cached and cached[0] == signature:
            return cached[1].copy()

    actual_hash = _sha256(path)
    if actual_hash != spec.video_sha256:
        raise RuntimeError(
            "reference video SHA-256 mismatch: "
            f"expected {spec.video_sha256}, got {actual_hash}"
        )

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open reference video: {path}")
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, spec.frame_time_s * 1000.0)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok or image is None:
        raise RuntimeError(
            f"cannot decode reference frame at {spec.frame_time_s:.3f}s"
        )
    if image.shape[:2] != (spec.height, spec.width):
        raise RuntimeError(
            "reference frame shape mismatch: "
            f"expected {spec.width}x{spec.height}, "
            f"got {image.shape[1]}x{image.shape[0]}"
        )

    with _reference_cache_lock:
        _reference_cache[spec.reference_id] = (signature, image.copy())
    return image


def register_reference_package(package_path: str) -> dict:
    """Validate and register one read-only reference model package."""
    spec = _read_reference_manifest(package_path)
    with _reference_specs_lock:
        existing = REFERENCE_SPECS.get(spec.reference_id)
        if existing is not None and not _same_reference_contract(existing, spec):
            raise ValueError(
                "reference_id already exists with a different immutable contract: "
                f"{spec.reference_id}"
            )

    # SHA, frame timestamp, codec, and exact image shape are checked before the
    # selection is made visible to an operator.
    _load_reference(spec)

    with _reference_specs_lock:
        existing = REFERENCE_SPECS.get(spec.reference_id)
        if existing is not None and not _same_reference_contract(existing, spec):
            raise ValueError(
                "reference_id was concurrently registered with a different contract: "
                f"{spec.reference_id}"
            )
        REFERENCE_SPECS[spec.reference_id] = spec
    return _reference_metadata(spec)


def _snapshot_url() -> str:
    configured = os.environ.get("CYCLO_LAYOUT_HEAD_SNAPSHOT_URL", "").strip()
    if configured:
        return configured
    port = os.environ.get("CYCLO_WEB_VIDEO_SERVER_PORT", "7085")
    return (
        f"http://127.0.0.1:{port}/snapshot?topic={HEAD_TOPIC}"
        "&width=640&height=480"
    )


def _capture_live_frame(timeout_s: float = 3.0) -> np.ndarray:
    request = urllib.request.Request(
        _snapshot_url(),
        headers={"Accept": "image/jpeg", "User-Agent": "cyclo-layout-alignment/1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            length = response.headers.get("Content-Length")
            if length and int(length) > 8 * 1024 * 1024:
                raise RuntimeError("head snapshot exceeds 8 MiB limit")
            payload = response.read(8 * 1024 * 1024 + 1)
    except Exception as exc:
        raise RuntimeError(f"head snapshot unavailable: {exc}") from exc
    if len(payload) > 8 * 1024 * 1024:
        raise RuntimeError("head snapshot exceeds 8 MiB limit")
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("head snapshot is not a decodable image")
    return image


def _long_line(
    image: np.ndarray,
    *,
    midpoint_y: tuple[float, float],
    midpoint_x: tuple[float, float],
    slope_range: tuple[float, float],
    min_length: float,
    endpoint_x: Optional[tuple[float, float]] = None,
) -> tuple[float, float, list[int], float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 720,
        threshold=40,
        minLineLength=int(min_length),
        maxLineGap=30,
    )
    candidates = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if x2 == x1:
                continue
            if x2 < x1:
                x1, x2, y1, y2 = x2, x1, y2, y1
            slope = (y2 - y1) / (x2 - x1)
            length = float(np.hypot(x2 - x1, y2 - y1))
            mx = (x1 + x2) / 2.0
            my = (y1 + y2) / 2.0
            if not (midpoint_y[0] < my < midpoint_y[1]):
                continue
            if not (midpoint_x[0] < mx < midpoint_x[1]):
                continue
            if not (slope_range[0] < slope < slope_range[1]):
                continue
            if length < min_length:
                continue
            if endpoint_x and not (
                endpoint_x[0] <= x1 <= endpoint_x[1]
                and endpoint_x[0] <= x2 <= endpoint_x[1]
            ):
                continue
            candidates.append((length, int(x1), int(y1), int(x2), int(y2)))
    if not candidates:
        raise RuntimeError("required workspace edge was not detected")
    length, x1, y1, x2, y2 = max(candidates)
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return float(slope), float(intercept), [x1, y1, x2, y2], float(length)


def _table_top_line(image: np.ndarray):
    return _long_line(
        image,
        midpoint_y=(60, 180),
        midpoint_x=(250, 520),
        slope_range=(-0.25, 0.05),
        min_length=120,
    )


def _board_bottom_line(image: np.ndarray):
    return _long_line(
        image,
        midpoint_y=(390, 475),
        midpoint_x=(285, 390),
        slope_range=(0.02, 0.30),
        min_length=110,
        endpoint_x=(180, 520),
    )


def _fixed_anchor(
    reference: np.ndarray,
    live: np.ndarray,
    roi: tuple[int, int, int, int],
) -> tuple[list[float], float]:
    x0, y0, x1, y1 = roi
    ref = cv2.equalizeHist(
        cv2.cvtColor(reference[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    ).astype(np.float32) / 255.0
    cur = cv2.equalizeHist(
        cv2.cvtColor(live[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    ).astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    correlation, warp = cv2.findTransformECC(
        ref,
        cur,
        warp,
        cv2.MOTION_TRANSLATION,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
        None,
        3,
    )
    return [float(warp[0, 2]), float(warp[1, 2])], float(correlation)


def _line_metrics(
    reference_line,
    live_line,
    x: float,
    vertical_cm_per_px: float,
) -> dict:
    ref_slope, ref_intercept, ref_segment, ref_length = reference_line
    live_slope, live_intercept, live_segment, live_length = live_line
    ref_y = ref_slope * x + ref_intercept
    live_y = live_slope * x + live_intercept
    ref_angle = float(np.degrees(np.arctan(ref_slope)))
    live_angle = float(np.degrees(np.arctan(live_slope)))
    vertical_error_px = float(live_y - ref_y)
    return {
        "reference_segment_px": ref_segment,
        "live_segment_px": live_segment,
        "vertical_error_px": vertical_error_px,
        "vertical_error_cm": vertical_error_px * vertical_cm_per_px,
        "angle_error_deg": float(live_angle - ref_angle),
        "scale_error_pct": float((live_length / ref_length - 1.0) * 100.0),
    }


def _status(value: bool) -> Literal["PASS", "FAIL"]:
    return "PASS" if value else "FAIL"


def _guidance(table: Optional[dict], board: Optional[dict]) -> list[str]:
    """Return approximate, physical-language corrections for human operators."""
    messages = []
    if table:
        table_y_cm = table["vertical_error_cm"]
        if abs(table["vertical_error_px"]) > 3.0:
            direction = "toward the robot" if table_y_cm < 0 else "away from the robot"
            messages.append(
                f"Move the table {direction} about {abs(table_y_cm):.1f} cm."
            )
        angle = table["angle_error_deg"]
        if abs(angle) > 0.3:
            direction = "counterclockwise" if angle < 0 else "clockwise"
            messages.append(f"Rotate the table {direction} by about {abs(angle):.2f}°.")
    else:
        messages.append("The table edge was not detected. Check for occlusion and poor lighting.")
    if board:
        board_y_cm = board["vertical_error_cm"]
        if abs(board["vertical_error_px"]) > 5.0:
            direction = "toward the robot" if board_y_cm < 0 else "away from the robot"
            messages.append(
                f"Move the foam board {direction} about {abs(board_y_cm):.1f} cm."
            )
        board_angle = board["angle_error_deg"]
        if abs(board_angle) > 0.5:
            direction = "counterclockwise" if board_angle < 0 else "clockwise"
            messages.append(
                f"Rotate the foam board {direction} by about {abs(board_angle):.2f}°."
            )
    if not messages:
        messages.append("The workspace geometry matches the selected reference.")
    return messages


def _encode_jpeg(image: np.ndarray, quality: int = 78) -> str:
    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("failed to encode alignment view")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _render_views(
    reference: np.ndarray,
    live: np.ndarray,
    spec: ReferenceSpec,
    metrics: dict,
) -> dict:
    alpha = cv2.addWeighted(reference, 0.5, live, 0.5, 0)
    annotated = alpha.copy()
    x0, y0, x1, y1 = spec.anchor_roi
    cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
    for key, colors in (
        ("table", ((255, 255, 0), (0, 0, 255))),
        ("board", ((255, 180, 0), (0, 80, 255))),
    ):
        item = metrics.get(key)
        if not item or "reference_segment_px" not in item:
            continue
        rx1, ry1, rx2, ry2 = item["reference_segment_px"]
        lx1, ly1, lx2, ly2 = item["live_segment_px"]
        cv2.line(annotated, (rx1, ry1), (rx2, ry2), colors[0], 2, cv2.LINE_AA)
        cv2.line(annotated, (lx1, ly1), (lx2, ly2), colors[1], 2, cv2.LINE_AA)

    ref_edges = cv2.Canny(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), 50, 140)
    live_edges = cv2.Canny(cv2.cvtColor(live, cv2.COLOR_BGR2GRAY), 50, 140)
    edges = (alpha.astype(np.float32) * 0.30).astype(np.uint8)
    edges[ref_edges > 0] = (255, 255, 0)
    edges[live_edges > 0] = (0, 0, 255)
    edges[(ref_edges > 0) & (live_edges > 0)] = (255, 255, 255)

    return {
        "alpha": _encode_jpeg(annotated),
        "edges": _encode_jpeg(edges),
        "live": _encode_jpeg(live),
    }


def analyze_alignment(
    reference: np.ndarray,
    live: np.ndarray,
    spec: ReferenceSpec,
) -> dict:
    if live.shape[:2] != (spec.height, spec.width):
        return {
            "geometry_verdict": "UNKNOWN",
            "reason_code": "LIVE_SHAPE_MISMATCH",
            "metrics": {
                "camera": {
                    "status": "FAIL",
                    "expected_shape": [spec.height, spec.width],
                    "actual_shape": list(live.shape[:2]),
                },
                "table": {"status": "UNKNOWN"},
                "board": {"status": "UNKNOWN"},
            },
            "guidance": [
                "Restore the head-camera resolution and rotation contract before continuing."
            ],
            "views": {},
        }

    try:
        shift, correlation = _fixed_anchor(reference, live, spec.anchor_roi)
    except cv2.error:
        shift, correlation = [float("inf"), float("inf")], 0.0
    shift_norm = float(np.hypot(*shift))
    if correlation < 0.95:
        camera_status = "UNKNOWN"
        camera_reason = "CAMERA_ANCHOR_OCCLUDED_OR_CHANGED"
    elif shift_norm > 2.0:
        camera_status = "FAIL"
        camera_reason = "CAMERA_OR_ROBOT_POSE_MISMATCH"
    else:
        camera_status = "PASS"
        camera_reason = "OK"

    metrics = {
        "camera": {
            "status": camera_status,
            "reason_code": camera_reason,
            "translation_px": shift,
            "translation_norm_px": shift_norm,
            "ecc": correlation,
            "thresholds": {"translation_norm_px_max": 2.0, "ecc_min": 0.95},
        },
        "table": {"status": "UNKNOWN"},
        "board": {"status": "UNKNOWN"},
    }
    if camera_status != "PASS":
        return {
            "geometry_verdict": camera_status,
            "reason_code": camera_reason,
            "metrics": metrics,
            "guidance": [
                "The camera or robot reference pose does not match. Resolve it before moving the table."
            ],
            "views": _render_views(reference, live, spec, metrics),
        }

    try:
        table = _line_metrics(
            _table_top_line(reference),
            _table_top_line(live),
            320,
            spec.vertical_cm_per_px,
        )
        table_pass = (
            abs(table["vertical_error_px"]) <= 3.0
            and abs(table["angle_error_deg"]) <= 0.3
        )
        table.update({
            "status": _status(table_pass),
            "thresholds": {
                "vertical_error_px_max": 3.0,
                "vertical_error_cm_max": 3.0 * spec.vertical_cm_per_px,
                "angle_error_deg_max": 0.3,
            },
        })
        metrics["table"] = table
    except RuntimeError:
        table = None
        metrics["table"] = {
            "status": "UNKNOWN",
            "reason_code": "TABLE_EDGE_NOT_DETECTED",
        }

    try:
        board = _line_metrics(
            _board_bottom_line(reference),
            _board_bottom_line(live),
            360,
            spec.vertical_cm_per_px,
        )
        board_pass = (
            abs(board["vertical_error_px"]) <= 5.0
            and abs(board["angle_error_deg"]) <= 0.5
            and abs(board["scale_error_pct"]) <= 5.0
        )
        board.update({
            "status": _status(board_pass),
            "thresholds": {
                "vertical_error_px_max": 5.0,
                "vertical_error_cm_max": 5.0 * spec.vertical_cm_per_px,
                "angle_error_deg_max": 0.5,
                "scale_error_pct_max": 5.0,
            },
        })
        metrics["board"] = board
    except RuntimeError:
        board = None
        metrics["board"] = {
            "status": "UNKNOWN",
            "reason_code": "BOARD_EDGE_NOT_DETECTED",
        }

    statuses = [metrics["table"]["status"], metrics["board"]["status"]]
    if "FAIL" in statuses:
        verdict = "FAIL"
        reason = "WORKSPACE_GEOMETRY_MISMATCH"
    elif "UNKNOWN" in statuses:
        verdict = "UNKNOWN"
        reason = "WORKSPACE_FEATURE_NOT_DETECTED"
    else:
        verdict = "PASS"
        reason = "OK"
    return {
        "geometry_verdict": verdict,
        "reason_code": reason,
        "metrics": metrics,
        "guidance": _guidance(table, board),
        "views": _render_views(reference, live, spec, metrics),
    }


class AlignmentManager:
    def __init__(self) -> None:
        self._sessions: dict[str, AlignmentSession] = {}
        self._lock = threading.Lock()

    def start(self, reference_id: str) -> dict:
        spec = _get_reference_spec(reference_id)
        if spec is None:
            raise KeyError(f"unknown reference: {reference_id}")
        _load_reference(spec)
        session_id = uuid.uuid4().hex
        session = AlignmentSession(
            session_id=session_id,
            reference_id=reference_id,
            created_monotonic=time.monotonic(),
        )
        with self._lock:
            self._expire_locked()
            self._sessions[session_id] = session
        return {"session_id": session_id, "reference_id": reference_id}

    def sample(
        self,
        session_id: str,
        *,
        scene_confirmed: Optional[bool] = None,
        live: Optional[np.ndarray] = None,
    ) -> dict:
        # ``scene_confirmed`` is intentionally ignored. It remains in the call
        # signature only so a still-open older browser cannot break the API.
        del scene_confirmed
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError("alignment session is missing or expired")
        spec = _get_reference_spec(session.reference_id)
        if spec is None:
            raise KeyError(f"unknown reference: {session.reference_id}")
        with session.lock:
            reference = _load_reference(spec)
            current = _capture_live_frame() if live is None else live.copy()
            result = analyze_alignment(reference, current, spec)
            geometry_pass = result["geometry_verdict"] == "PASS"
            overall_pass = geometry_pass
            if overall_pass:
                session.stable_count += 1
            else:
                session.stable_count = 0
                session.receipt = None

            if session.stable_count >= 30 and session.receipt is None:
                now = time.time()
                session.receipt = {
                    "receipt_id": uuid.uuid4().hex,
                    "reference_id": spec.reference_id,
                    "reference_sha256": spec.video_sha256,
                    "issued_at_unix_s": now,
                    "expires_at_unix_s": now + 300.0,
                    "advisory_only": True,
                    "geometry_only": True,
                }
            if not geometry_pass:
                overall_verdict = result["geometry_verdict"]
            elif session.stable_count < 30:
                overall_verdict = "UNKNOWN"
            else:
                overall_verdict = "PASS"
            result.update({
                "session_id": session_id,
                "instant_verdict": "PASS" if overall_pass else "NOT_READY",
                "overall_verdict": overall_verdict,
                "geometry_only": True,
                "stable_count": session.stable_count,
                "stable_required": 30,
                "receipt": session.receipt,
                "sampled_at_unix_s": time.time(),
            })
            session.last_result = result
            return result

    def status(self, session_id: str) -> dict:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError("alignment session is missing or expired")
        return session.last_result or {
            "session_id": session_id,
            "overall_verdict": "UNKNOWN",
            "stable_count": 0,
            "stable_required": 30,
        }

    def stop(self, session_id: str) -> dict:
        with self._lock:
            existed = self._sessions.pop(session_id, None) is not None
        return {"ok": existed, "session_id": session_id}

    def _expire_locked(self) -> None:
        cutoff = time.monotonic() - 15 * 60
        expired = [
            session_id for session_id, session in self._sessions.items()
            if session.created_monotonic < cutoff
        ]
        for session_id in expired:
            self._sessions.pop(session_id, None)


manager = AlignmentManager()


def _reference_metadata(spec: ReferenceSpec) -> dict:
    path = _video_path(spec)
    return {
        "reference_id": spec.reference_id,
        "model_name": spec.model_name,
        "task": spec.task,
        "episode": spec.episode,
        "segment": spec.segment,
        "camera": spec.camera,
        "topic": spec.topic,
        "frame_time_s": spec.frame_time_s,
        "width": spec.width,
        "height": spec.height,
        "video_sha256": spec.video_sha256,
        "package_path": spec.package_path,
        "distance_estimate": {
            "vertical_cm_per_px": spec.vertical_cm_per_px,
            "quality": "approximate",
        },
        "available": path.is_file(),
        "read_only": True,
    }


@router.get("/references")
async def list_references() -> dict:
    with _reference_specs_lock:
        specs = list(REFERENCE_SPECS.values())
    return {"references": [_reference_metadata(spec) for spec in specs]}


@router.post("/references/register")
async def register_reference(request: ReferenceRegisterRequest) -> dict:
    try:
        return await asyncio.to_thread(
            register_reference_package,
            request.package_path,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/references/{reference_id}/image")
async def reference_image(reference_id: str) -> Response:
    spec = _get_reference_spec(reference_id)
    if spec is None:
        raise HTTPException(404, f"unknown reference: {reference_id}")
    try:
        image = await asyncio.to_thread(_load_reference, spec)
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not ok:
        raise HTTPException(500, "failed to encode reference image")
    return Response(
        content=encoded.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300", "X-Reference-SHA256": spec.video_sha256},
    )


@router.post("/check/start")
async def start_check(request: AlignmentStartRequest) -> dict:
    try:
        return await asyncio.to_thread(manager.start, request.reference_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/check/{session_id}/sample")
async def sample_check(session_id: str, request: AlignmentSampleRequest) -> dict:
    try:
        return await asyncio.to_thread(
            manager.sample,
            session_id,
            scene_confirmed=request.scene_confirmed,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/check/{session_id}/status")
async def check_status(session_id: str) -> dict:
    try:
        return manager.status(session_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/check/stop")
async def stop_check(request: AlignmentStopRequest) -> dict:
    return manager.stop(request.session_id)
