#!/usr/bin/env python3
"""Build and preview-validate low-noise and natural-random right-arm waypoints."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "right_waypoints_diversified_24"
LOW_OUTPUT = ROOT / "right_waypoints_diversified_24_v2_low_noise"
RANDOM_OUTPUT = ROOT / "right_waypoints_diversified_24_v3_natural_random"
NOMINAL_FILE = SOURCE / "right_waypoints_nominal.json"
UI_BASE = "http://127.0.0.1:8766"

# The original set perturbs waypoint 454 through 590. Waypoint 453 and the
# final target at waypoint 591 are exact anchors.
ANCHOR_START = 452
MODIFIED_START = 453
MODIFIED_STOP = 590
FINAL_INDEX = 590
SELECTED_START = 457
SELECTED_STOP = 591
MAX_JOINT_STEP_RAD = 0.05
ENDPOINT_BRIDGE_SEGMENTS = 14
ENDPOINT_BRIDGE_INSERT_COUNT = ENDPOINT_BRIDGE_SEGMENTS - 1


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compact_json_bytes(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def api(path: str, payload: dict | None = None, timeout: float = 90.0) -> dict:
    data = None if payload is None else compact_json_bytes(payload)
    request = urllib.request.Request(
        UI_BASE + path,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{path}: HTTP {error.code}: {body}") from error


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        raise ValueError("zero quaternion")
    return q / norm


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quaternion_inverse(q: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(q)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quaternion_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(q)
    if q[3] < 0.0:
        q = -q
    xyz_norm = float(np.linalg.norm(q[:3]))
    if xyz_norm < 1.0e-12:
        return np.zeros(3)
    angle = 2.0 * math.atan2(xyz_norm, max(-1.0, min(1.0, float(q[3]))))
    return q[:3] * (angle / xyz_norm)


def rotvec_to_quaternion(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1.0e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = v / angle
    return np.r_[axis * math.sin(angle / 2.0), math.cos(angle / 2.0)]


def quaternion_slerp(a: np.ndarray, b: np.ndarray, fraction: float) -> np.ndarray:
    a = normalize_quaternion(a)
    b = normalize_quaternion(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        return normalize_quaternion(a + fraction * (b - a))
    theta = math.acos(dot)
    return (
        math.sin((1.0 - fraction) * theta) * a
        + math.sin(fraction * theta) * b
    ) / math.sin(theta)


def insert_linear_endpoint_bridge(data: dict) -> dict:
    """Fill the missing waypoint-590-to-endpoint span with a straight bridge."""
    if len(data.get("waypoints", [])) != FINAL_INDEX + 1:
        raise ValueError("endpoint bridge expects the original 591-waypoint layout")
    result = copy.deepcopy(data)
    start = result["waypoints"][FINAL_INDEX - 1]  # original waypoint 590
    endpoint = result["waypoints"][FINAL_INDEX]  # original waypoint 591
    start_joints = np.asarray(start["joint_positions_rad"], dtype=float)
    endpoint_joints = np.asarray(endpoint["joint_positions_rad"], dtype=float)
    start_position = np.asarray(start["position_m"], dtype=float)
    endpoint_position = np.asarray(endpoint["position_m"], dtype=float)
    start_orientation = np.asarray(start["orientation_xyzw"], dtype=float)
    endpoint_orientation = np.asarray(endpoint["orientation_xyzw"], dtype=float)
    name_prefix = str(start.get("name") or "오른팔").rsplit(" 지점 ", 1)[0]
    inserted = []
    for step in range(1, ENDPOINT_BRIDGE_SEGMENTS):
        fraction = step / ENDPOINT_BRIDGE_SEGMENTS
        waypoint = copy.deepcopy(start)
        joints = (
            (1.0 - fraction) * start_joints
            + fraction * endpoint_joints
        )
        waypoint["joint_positions_rad"] = joints.tolist()
        waypoint["gripper_rad"] = float(joints[-1])
        waypoint["position_m"] = (
            (1.0 - fraction) * start_position
            + fraction * endpoint_position
        ).tolist()
        waypoint["orientation_xyzw"] = quaternion_slerp(
            start_orientation, endpoint_orientation, fraction
        ).tolist()
        waypoint["dwell_s"] = 0.0
        waypoint["name"] = (
            f"{name_prefix} 지점 {FINAL_INDEX + step} "
            "(끝점 직선보간)"
        )
        inserted.append(waypoint)
    final_waypoint = copy.deepcopy(endpoint)
    final_waypoint["name"] = (
        f"{name_prefix} 지점 "
        f"{FINAL_INDEX + 1 + ENDPOINT_BRIDGE_INSERT_COUNT} (고정 끝점)"
    )
    result["waypoints"] = (
        result["waypoints"][:FINAL_INDEX]
        + inserted
        + [final_waypoint]
    )
    result["end_waypoint"] = len(result["waypoints"])
    return result


def quaternion_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    dot = abs(float(np.dot(normalize_quaternion(a), normalize_quaternion(b))))
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def waypoint_arrays(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joints = np.asarray([w["joint_positions_rad"] for w in data["waypoints"]], dtype=float)
    positions = np.asarray([w["position_m"] for w in data["waypoints"]], dtype=float)
    orientations = np.asarray([w["orientation_xyzw"] for w in data["waypoints"]], dtype=float)
    return joints, positions, orientations


def source_variant(variant_id: int) -> Path:
    matches = sorted(SOURCE.glob(f"right_waypoints_diverse_{variant_id:02d}_*.json"))
    if len(matches) != 1:
        raise RuntimeError(f"variant {variant_id}: expected one source file, got {matches}")
    return matches[0]


def tree_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.iterdir() if p.is_file()):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def smooth_random_pair(seed: int, count: int) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    progress = np.linspace(0.0, 1.0, count)
    knot_count = int(rng.integers(7, 11))
    interior = np.sort(rng.uniform(0.04, 0.96, size=knot_count - 2))
    knots = np.r_[0.0, interior, 1.0]
    values = rng.normal(0.0, 1.0, size=(knot_count, 2))
    values[0] = 0.0
    values[-1] = 0.0
    curves = np.column_stack([
        np.interp(progress, knots, values[:, axis]) for axis in range(2)
    ])

    # Gaussian low-pass filtering removes piecewise-linear corners. The only
    # deterministic envelope is a short endpoint taper needed to connect the
    # unchanged anchor poses with zero slope.
    radius = 21
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / 8.0) ** 2)
    kernel /= kernel.sum()
    for axis in range(2):
        for _ in range(2):
            padded = np.pad(curves[:, axis], radius, mode="edge")
            curves[:, axis] = np.convolve(padded, kernel, mode="valid")

    def smoothstep(v: np.ndarray) -> np.ndarray:
        v = np.clip(v, 0.0, 1.0)
        return v * v * (3.0 - 2.0 * v)

    taper_width = float(rng.uniform(0.10, 0.16))
    taper = np.minimum(
        smoothstep(progress / taper_width),
        smoothstep((1.0 - progress) / taper_width),
    )
    curves *= taper[:, None]
    target_fraction = float(rng.uniform(0.24, 0.50))
    current_peak = float(np.linalg.norm(curves, axis=1).max())
    curves *= target_fraction / current_peak
    curves[0] = 0.0
    curves[-1] = 0.0
    peak_index = int(np.linalg.norm(curves, axis=1).argmax())
    return curves[:, 0], curves[:, 1], {
        "seed": seed,
        "control_knot_count": knot_count,
        "endpoint_taper_fraction": taper_width,
        "target_peak_fraction_of_original_level3": target_fraction,
        "peak_progress": float(progress[peak_index]),
    }


def relative_rotvecs(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    output = np.zeros((len(reference), 3), dtype=float)
    for index, (a, b) in enumerate(zip(reference, target)):
        output[index] = quaternion_to_rotvec(
            quaternion_multiply(quaternion_inverse(a), b)
        )
    return output


def build_low_candidates(nominal: dict) -> list[dict]:
    nominal_joints, nominal_positions, nominal_orientations = waypoint_arrays(nominal)
    candidates = []
    for variant_id in range(1, 25):
        source_path = source_variant(variant_id)
        source = load_json(source_path)
        source_joints, source_positions, source_orientations = waypoint_arrays(source)
        result = copy.deepcopy(nominal)
        expected_positions = nominal_positions.copy()
        expected_orientations = nominal_orientations.copy()
        sl = slice(MODIFIED_START, MODIFIED_STOP)
        mixed = nominal_joints[sl] + 0.5 * (source_joints[sl] - nominal_joints[sl])
        expected_positions[sl] = nominal_positions[sl] + 0.5 * (
            source_positions[sl] - nominal_positions[sl]
        )
        for index in range(MODIFIED_START, MODIFIED_STOP):
            expected_orientations[index] = quaternion_slerp(
                nominal_orientations[index], source_orientations[index], 0.5
            )
            waypoint = result["waypoints"][index]
            waypoint["joint_positions_rad"] = mixed[index - MODIFIED_START].tolist()
            waypoint["gripper_rad"] = float(mixed[index - MODIFIED_START, -1])
            waypoint["position_m"] = expected_positions[index].tolist()
            waypoint["orientation_xyzw"] = expected_orientations[index].tolist()
            waypoint["name"] = f"오른팔 저노이즈 {variant_id:02d} 지점 {index + 1}"
        # Preserve the exact final target and every field outside the modified range.
        result["waypoints"][FINAL_INDEX] = copy.deepcopy(nominal["waypoints"][FINAL_INDEX])
        result = insert_linear_endpoint_bridge(result)
        _, expected_positions, expected_orientations = waypoint_arrays(result)
        level = (variant_id - 1) // 8 + 1
        direction = ((variant_id - 1) % 8) * 45
        candidates.append({
            "kind": "low",
            "variant_id": variant_id,
            "direction_deg": direction,
            "level": level,
            "intended_amplitude_mm": [0.25, 0.50, 0.75][level - 1],
            "intended_tilt_deg": [0.125, 0.250, 0.375][level - 1],
            "filename": f"right_waypoints_low_noise_{variant_id:02d}_dir{direction:03d}_level{level}.json",
            "data": result,
            "expected_positions": expected_positions,
            "expected_orientations": expected_orientations,
            "source_positions": source_positions,
        })
    return candidates


def build_random_candidates(nominal: dict) -> list[dict]:
    nominal_joints, nominal_positions, nominal_orientations = waypoint_arrays(nominal)
    sources = {variant_id: load_json(source_variant(variant_id)) for variant_id in (17, 19, 21, 23)}
    arrays = {variant_id: waypoint_arrays(data) for variant_id, data in sources.items()}
    index = np.arange(MODIFIED_START, MODIFIED_STOP)
    progress = (index - ANCHOR_START) / (FINAL_INDEX - ANCHOR_START)
    envelope = np.sin(np.pi * progress) ** 2

    # Opposite level-3 trajectories cancel their even-order IK terms and form
    # local response bases for two independent lateral/tilt directions.
    joint_x = (arrays[17][0][index] - arrays[21][0][index]) / (2.0 * envelope[:, None])
    joint_y = (arrays[19][0][index] - arrays[23][0][index]) / (2.0 * envelope[:, None])
    position_x = (arrays[17][1][index] - arrays[21][1][index]) / (2.0 * envelope[:, None])
    position_y = (arrays[19][1][index] - arrays[23][1][index]) / (2.0 * envelope[:, None])
    rotations = {
        variant_id: relative_rotvecs(nominal_orientations, values[2])
        for variant_id, values in arrays.items()
    }
    rotation_x = (rotations[17][index] - rotations[21][index]) / (2.0 * envelope[:, None])
    rotation_y = (rotations[19][index] - rotations[23][index]) / (2.0 * envelope[:, None])

    candidates = []
    for variant_id in range(1, 25):
        seed = 2026093000 + variant_id
        fx, fy, random_meta = smooth_random_pair(seed, len(index))
        result = copy.deepcopy(nominal)
        expected_positions = nominal_positions.copy()
        expected_orientations = nominal_orientations.copy()
        desired_joints = nominal_joints[index] + fx[:, None] * joint_x + fy[:, None] * joint_y
        expected_positions[index] = (
            nominal_positions[index]
            + fx[:, None] * position_x
            + fy[:, None] * position_y
        )
        desired_rotvec = fx[:, None] * rotation_x + fy[:, None] * rotation_y
        for local, waypoint_index in enumerate(index):
            expected_orientations[waypoint_index] = normalize_quaternion(
                quaternion_multiply(
                    nominal_orientations[waypoint_index],
                    rotvec_to_quaternion(desired_rotvec[local]),
                )
            )
            waypoint = result["waypoints"][waypoint_index]
            waypoint["joint_positions_rad"] = desired_joints[local].tolist()
            waypoint["gripper_rad"] = float(desired_joints[local, -1])
            waypoint["position_m"] = expected_positions[waypoint_index].tolist()
            waypoint["orientation_xyzw"] = expected_orientations[waypoint_index].tolist()
            waypoint["name"] = f"오른팔 자연 랜덤 {variant_id:02d} 지점 {waypoint_index + 1}"
        result["waypoints"][FINAL_INDEX] = copy.deepcopy(nominal["waypoints"][FINAL_INDEX])
        candidates.append({
            "kind": "random",
            "variant_id": variant_id,
            "filename": f"right_waypoints_natural_random_{variant_id:02d}_seed{seed}.json",
            "data": result,
            "expected_positions": expected_positions,
            "expected_orientations": expected_orientations,
            "random_meta": random_meta,
        })
    return candidates


def validate_candidate(candidate: dict, nominal: dict) -> tuple[dict, dict]:
    start_time = time.monotonic()
    result = api("/api/waypoints/import", candidate["data"])
    if not result.get("success"):
        raise RuntimeError(result)
    preview = api("/api/actions/preview", {"arm": "right"})
    if not preview.get("success") or "JOINT_CONTINUOUS" not in preview.get("message", ""):
        raise RuntimeError(f"preview failed: {preview}")
    state = api("/api/state?arm=right")
    exported = api("/api/waypoints/export?arm=right")
    expected_waypoint_count = len(candidate["data"]["waypoints"])
    if len(exported.get("waypoints", [])) != expected_waypoint_count:
        raise RuntimeError(
            f"UI export did not retain all {expected_waypoint_count} waypoints"
        )

    actual_joints, actual_positions, actual_orientations = waypoint_arrays(exported)
    nominal_joints, nominal_positions, nominal_orientations = waypoint_arrays(nominal)
    expected_positions = candidate["expected_positions"]
    expected_orientations = candidate["expected_orientations"]
    sl = slice(MODIFIED_START, MODIFIED_STOP)
    selected = actual_joints[SELECTED_START:]
    max_step = float(np.abs(np.diff(selected, axis=0)).max())
    fk_position_errors = np.linalg.norm(actual_positions[sl] - expected_positions[sl], axis=1)
    fk_orientation_errors = np.asarray([
        quaternion_angle_deg(actual, expected)
        for actual, expected in zip(actual_orientations[sl], expected_orientations[sl])
    ])
    lateral = np.linalg.norm(actual_positions[:, :2] - nominal_positions[:, :2], axis=1)
    orientation_offsets = np.asarray([
        quaternion_angle_deg(actual, base)
        for actual, base in zip(actual_orientations, nominal_orientations)
    ])
    insertion_positions = actual_positions[MODIFIED_START:]
    z_differences = np.diff(insertion_positions[:, 2])
    endpoint_index = len(nominal_joints) - 1
    endpoint_joint_error = float(np.abs(actual_joints[endpoint_index] - nominal_joints[endpoint_index]).max())
    endpoint_position_error = float(np.linalg.norm(
        actual_positions[endpoint_index] - nominal_positions[endpoint_index]
    ))
    endpoint_orientation_error = quaternion_angle_deg(
        actual_orientations[endpoint_index], nominal_orientations[endpoint_index]
    )
    trajectory = state.get("trajectory") or {}

    offsets_mm = (actual_positions[sl, :2] - nominal_positions[sl, :2]) * 1000.0
    second_difference = np.diff(offsets_mm, n=2, axis=0)
    max_second_difference_mm = float(
        np.linalg.norm(second_difference, axis=1).max(initial=0.0)
    )
    extrema = 0
    for axis in range(2):
        derivative = np.diff(offsets_mm[:, axis])
        signs = np.sign(derivative)
        signs[signs == 0] = 1
        extrema += int(np.count_nonzero(signs[1:] != signs[:-1]))

    bridge_start_index = FINAL_INDEX - 1  # original waypoint 590
    bridge_positions = actual_positions[bridge_start_index:]
    straight_bridge = np.linspace(
        bridge_positions[0], bridge_positions[-1], len(bridge_positions)
    )
    bridge_line_errors = np.linalg.norm(
        bridge_positions - straight_bridge, axis=1
    )
    bridge_steps = np.linalg.norm(np.diff(bridge_positions, axis=0), axis=1)

    report = {
        "variant_id": candidate["variant_id"],
        "filename": candidate["filename"],
        "generation_method": "half_scale_structured" if candidate["kind"] == "low" else "seeded_smooth_irregular",
        "preview": preview["message"],
        "trajectory_samples": int(trajectory.get("sample_count", 0)),
        "trajectory_duration_s": float(trajectory.get("duration_s", 0.0)),
        "max_joint_step_rad": max_step,
        "max_fk_position_error_m": float(fk_position_errors.max(initial=0.0)),
        "max_fk_orientation_error_deg": float(fk_orientation_errors.max(initial=0.0)),
        "max_lateral_offset_mm": float(lateral.max(initial=0.0) * 1000.0),
        "max_orientation_offset_deg": float(orientation_offsets.max(initial=0.0)),
        "max_lateral_second_difference_mm": max_second_difference_mm,
        "lateral_local_extrema_count": extrema,
        "final_pose_preserved": (
            endpoint_joint_error <= 1.0e-12
            and endpoint_position_error <= 1.0e-10
            and endpoint_orientation_error <= 1.0e-7
        ),
        "final_joint_error_rad": endpoint_joint_error,
        "final_position_error_m": endpoint_position_error,
        "final_orientation_error_deg": endpoint_orientation_error,
        "endpoint_bridge_inserted_waypoints": ENDPOINT_BRIDGE_INSERT_COUNT,
        "endpoint_bridge_start_waypoint": FINAL_INDEX,
        "endpoint_waypoint": endpoint_index + 1,
        "endpoint_bridge_max_line_error_mm": float(
            bridge_line_errors.max(initial=0.0) * 1000.0
        ),
        "endpoint_bridge_step_mm_min": float(
            bridge_steps.min(initial=math.inf) * 1000.0
        ),
        "endpoint_bridge_step_mm_max": float(
            bridge_steps.max(initial=0.0) * 1000.0
        ),
        "z_monotonic": bool(np.all(z_differences < 0.0)),
        "largest_z_step_m": float(z_differences.max(initial=-math.inf)),
        "ui_publish_enabled": bool(state.get("publish_enabled")),
        "validation_mode": "preview_endpoint_only",
        "generation_wall_time_s": round(time.monotonic() - start_time, 3),
    }
    if candidate["kind"] == "low":
        source_lateral = np.linalg.norm(
            candidate["source_positions"][:MODIFIED_STOP, :2]
            - nominal_positions[:MODIFIED_STOP, :2],
            axis=1,
        ).max()
        report.update({
            "direction_deg": candidate["direction_deg"],
            "level": candidate["level"],
            "intended_amplitude_mm": candidate["intended_amplitude_mm"],
            "intended_tilt_deg": candidate["intended_tilt_deg"],
            "actual_to_source_lateral_ratio": float(lateral.max() / source_lateral),
        })
    else:
        report.update(candidate["random_meta"])

    common_pass = (
        report["trajectory_samples"] > 0
        and report["max_joint_step_rad"] <= MAX_JOINT_STEP_RAD
        and report["max_fk_position_error_m"] <= 5.0e-5
        and report["max_fk_orientation_error_deg"] <= 0.05
        and report["final_pose_preserved"]
        and report["endpoint_bridge_max_line_error_mm"] <= 0.15
        and report["z_monotonic"]
    )
    if candidate["kind"] == "low":
        method_pass = 0.35 <= report["actual_to_source_lateral_ratio"] <= 0.65
    else:
        method_pass = (
            report["max_lateral_offset_mm"] <= 0.85
            and report["max_lateral_second_difference_mm"] <= 0.025
            and report["lateral_local_extrema_count"] >= 3
        )
    report["validation_passed"] = bool(common_pass and method_pass)
    if not report["validation_passed"]:
        raise RuntimeError(f"validation failed: {json.dumps(report, ensure_ascii=False)}")
    return exported, report


def write_report(output: Path, reports: list[dict], metadata: dict) -> None:
    (output / "simulation_report.json").write_text(
        json.dumps({"metadata": metadata, "variants": reports}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fields = list(reports[0])
    with (output / "simulation_report.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)


def draw_visualization(output: Path, data_files: list[Path], nominal: dict, title: str) -> None:
    _, nominal_positions, _ = waypoint_arrays(nominal)
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 25), title, fill="black")
    colors = [
        (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
        (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    ]
    panels = [(80, 90, 1540, 430, 0, "X offset (mm)"), (80, 500, 1540, 840, 1, "Y offset (mm)")]
    curves = []
    maximum = 0.01
    for path in data_files:
        _, positions, _ = waypoint_arrays(load_json(path))
        offsets = (
            positions[MODIFIED_START:, :2]
            - nominal_positions[MODIFIED_START:, :2]
        ) * 1000.0
        curves.append(offsets)
        maximum = max(maximum, float(np.abs(offsets).max()))
    y_limit = math.ceil(maximum * 10.0) / 10.0
    for left, top, right, bottom, axis, label in panels:
        draw.rectangle((left, top, right, bottom), outline=(80, 80, 80), width=2)
        mid = (top + bottom) // 2
        draw.line((left, mid, right, mid), fill=(180, 180, 180), width=1)
        draw.text((left, top - 22), f"{label}; range +/-{y_limit:.1f}", fill="black")
        for number, offsets in enumerate(curves):
            points = []
            for sample, value in enumerate(offsets[:, axis]):
                x = left + sample * (right - left) / (len(offsets) - 1)
                y = mid - float(value) * (bottom - top) / (2.0 * y_limit)
                points.append((x, y))
            draw.line(points, fill=colors[number % len(colors)], width=2)
        draw.text((left, bottom + 8), "waypoint 454", fill="black")
        draw.text((right - 90, bottom + 8), str(len(nominal_positions)), fill="black")
    image.save(output / "trajectory_visualization.png")


def write_readme(output: Path, kind: str, reports: list[dict], metadata: dict) -> None:
    max_step = max(r["max_joint_step_rad"] for r in reports)
    max_fk_mm = max(r["max_fk_position_error_m"] for r in reports) * 1000.0
    max_fk_deg = max(r["max_fk_orientation_error_deg"] for r in reports)
    if kind == "low":
        method = (
            "기존 8방향 × 3단계의 형태를 유지하면서 관절 변위를 nominal 대비 50%로 줄였다. "
            "목표 횡방향 진폭은 0.25/0.50/0.75 mm이고, 자세 진폭은 "
            "0.125/0.250/0.375 deg이다."
        )
        naturalness = (
            f"- 실제 최대 횡방향 변위 범위: "
            f"{min(r['max_lateral_offset_mm'] for r in reports):.3f}–"
            f"{max(r['max_lateral_offset_mm'] for r in reports):.3f} mm\n"
        )
        endpoint_notes = (
            "- 원래 waypoint 591 끝점을 새 waypoint 604로 이동\n"
            "- waypoint 590–604: 직선 14구간(중간 waypoint 13개 추가)\n"
            "- 실행 구간: waypoint 458–604\n"
            "- 속도 배율: waypoint 454–604에서 6.79\n"
        )
    else:
        method = (
            "고정 방향과 단일 sin² envelope를 사용하지 않았다. 각 파일은 기록된 seed로 "
            "불규칙한 control knot를 만들고 저주파 필터와 짧은 양끝 taper만 적용해 자연스럽게 "
            "연결했다. 최대 횡방향 크기는 기존 level 3의 24~50% 범위이다."
        )
        naturalness = (
            f"- 실제 최대 횡방향 변위 범위: "
            f"{min(r['max_lateral_offset_mm'] for r in reports):.3f}–"
            f"{max(r['max_lateral_offset_mm'] for r in reports):.3f} mm\n"
            f"- 최대 횡방향 2차 변화량: "
            f"{max(r['max_lateral_second_difference_mm'] for r in reports):.6f} "
            f"mm/waypoint² (기준: 0.025)\n"
            f"- 궤적별 횡방향 국소 극값: "
            f"{min(r['lateral_local_extrema_count'] for r in reports)}–"
            f"{max(r['lateral_local_extrema_count'] for r in reports)}개 (최소 기준: 3)\n"
        )
        endpoint_notes = (
            "- 고정 목표: waypoint 591의 pose, arm joint, gripper\n"
            "- 실행 구간: waypoint 458–591\n"
            "- 속도 배율: waypoint 454–591에서 6.79\n"
        )
    text = f"""# Right-arm waypoint noise {kind} (24 variants)

기준 파일은 `../right_waypoints_diversified_24/right_waypoints_nominal.json`이다. 기존 데이터 폴더는 수정하지 않았다.

{method}

- 파일 수: 24
- 변경 구간: waypoint 454–590
{endpoint_notes.rstrip()}
- AI Worker Waypoint UI: 실행 API를 호출하지 않고 preview로만 검수
- UI preview 통과: {sum(bool(r['validation_passed']) for r in reports)}/24 (`JOINT_CONTINUOUS`)
- 최대 waypoint 관절 간격: {max_step:.9f} rad (제한: {MAX_JOINT_STEP_RAD:.2f} rad)
- 최대 FK 위치 오차: {max_fk_mm:.6f} mm
- 최대 FK 자세 오차: {max_fk_deg:.6f} deg
{naturalness.rstrip()}
- 최종 pose 보존: {sum(bool(r['final_pose_preserved']) for r in reports)}/24
- 끝점 직선구간 최대 UI FK 선 이탈: {max(r['endpoint_bridge_max_line_error_mm'] for r in reports):.6f} mm
- 삽입 Z 단조성 통과: {sum(bool(r['z_monotonic']) for r in reports)}/24
- 원본 폴더 SHA-256: `{metadata['source_tree_sha256']}`

세부 수치는 `simulation_report.json`, `simulation_report.csv`, `trajectory_visualization.png`에서 확인할 수 있다. UI preview는 IK/FK, 관절 제한, 연속 JOINT trajectory를 검증하지만 mesh collision, self-collision, 주변 물체 충돌은 계산하지 않는다.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def process_set(kind: str, candidates: list[dict], nominal: dict, output: Path, source_hash: str) -> None:
    reports = []
    if output.exists():
        report_path = output / "simulation_report.json"
        if not report_path.exists():
            raise RuntimeError(f"incomplete output has no resumable report: {output}")
        reports = load_json(report_path).get("variants", [])
    else:
        output.mkdir(parents=False)
        (output / "right_waypoints_nominal.json").write_text(
            json.dumps(nominal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    completed = {report["filename"]: report for report in reports if report.get("validation_passed")}
    files = []
    for number, candidate in enumerate(candidates, start=1):
        existing_path = output / candidate["filename"]
        if existing_path.exists() and candidate["filename"] in completed:
            files.append(existing_path)
            print(f"[{kind} {number:02d}/24] REUSE {existing_path.name}", flush=True)
            continue
        _, report = validate_candidate(candidate, nominal)
        path = existing_path
        path.write_text(
            json.dumps(candidate["data"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        reports.append(report)
        files.append(path)
        print(
            f"[{kind} {number:02d}/24] PASS {path.name} "
            f"step={report['max_joint_step_rad']:.6f} "
            f"lateral={report['max_lateral_offset_mm']:.4f}mm "
            f"preview={report['trajectory_samples']} samples",
            flush=True,
        )
        metadata = {
            "schema": "ai_worker_waypoint_simulation_report/v3",
            "kind": kind,
            "variant_count": len(reports),
            "all_passed": all(r["validation_passed"] for r in reports),
            "source_directory": str(SOURCE),
            "source_tree_sha256": source_hash,
            "ui_base": UI_BASE,
            "validation_mode": "preview_only_no_execute_api",
            "ui_publish_enabled_during_preview": report["ui_publish_enabled"],
            "validation_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_report(output, reports, metadata)
    draw_visualization(
        output,
        files,
        nominal,
        "Low-noise structured variants" if kind == "low" else "Natural irregular random variants",
    )
    metadata["variant_count"] = 24
    metadata["all_passed"] = True
    write_report(output, reports, metadata)
    write_readme(output, kind, reports, metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("low", "random", "both"), default="both")
    args = parser.parse_args()
    source_nominal = load_json(NOMINAL_FILE)
    if len(source_nominal.get("waypoints", [])) != 591:
        raise RuntimeError("nominal file must contain 591 waypoints")
    source_hash = tree_sha256(SOURCE)
    if args.set in ("low", "both"):
        low_nominal = insert_linear_endpoint_bridge(source_nominal)
        process_set(
            "low",
            build_low_candidates(source_nominal),
            low_nominal,
            LOW_OUTPUT,
            source_hash,
        )
    if args.set in ("random", "both"):
        process_set(
            "random",
            build_random_candidates(source_nominal),
            source_nominal,
            RANDOM_OUTPUT,
            source_hash,
        )
    if tree_sha256(SOURCE) != source_hash:
        raise RuntimeError("source directory changed during generation")
    print(f"SOURCE_UNCHANGED sha256={source_hash}", flush=True)


if __name__ == "__main__":
    main()
