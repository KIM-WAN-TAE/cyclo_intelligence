#!/usr/bin/env python3
"""Generate and UI-preview 30 start-400 right-arm waypoint trajectories."""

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


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "right_waypoints_diversified_24_v2_low_noise"
OUTPUT = ROOT / "right_waypoints_interpolated_30_start400"
NOMINAL_FILE = SOURCE / "right_waypoints_nominal.json"
UI_BASE = "http://127.0.0.1:8766"

START_WAYPOINT = 400
END_WAYPOINT = 591
BRANCH_START_INDEX = 399  # waypoint 400: common anchor
SOURCE_BRANCH_ANCHOR_INDEX = 452  # waypoint 453: source common anchor
SOURCE_FINAL_ANCHOR_INDEX = 590  # waypoint 591: source common anchor
FINAL_APPROACH_START_INDEX = 569  # waypoint 570
FINAL_INDEX = 590  # waypoint 591
SPEED_SCALE = 6.79
MAX_JOINT_STEP_RAD = 0.05
MAX_FK_POSITION_ERROR_M = 2.5e-4
SOURCE_DIRECTIONS = tuple(range(0, 360, 45))
TARGET_DIRECTIONS = tuple(range(0, 360, 36))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compact_json_bytes(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def api(path: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    body = None if payload is None else compact_json_bytes(payload)
    request = urllib.request.Request(
        UI_BASE + path,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{path}: HTTP {error.code}: {detail}") from error


def normalize_quaternion(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm <= 0.0:
        raise ValueError("zero quaternion")
    return value / norm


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


def quaternion_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    dot = abs(float(np.dot(normalize_quaternion(a), normalize_quaternion(b))))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply XYZW quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return normalize_quaternion(
        np.asarray(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ]
        )
    )


def quaternion_inverse(value: np.ndarray) -> np.ndarray:
    value = normalize_quaternion(value)
    return np.asarray([-value[0], -value[1], -value[2], value[3]])


def quaternion_to_rotvec(value: np.ndarray) -> np.ndarray:
    value = normalize_quaternion(value)
    if value[3] < 0.0:
        value = -value
    vector = value[:3]
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-12:
        return 2.0 * vector
    angle = 2.0 * math.atan2(norm, float(value[3]))
    return vector * (angle / norm)


def rotvec_to_quaternion(value: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(value))
    if angle < 1.0e-12:
        return normalize_quaternion(
            np.asarray([0.5 * value[0], 0.5 * value[1], 0.5 * value[2], 1.0])
        )
    scale = math.sin(0.5 * angle) / angle
    return np.asarray(
        [value[0] * scale, value[1] * scale, value[2] * scale, math.cos(0.5 * angle)]
    )


def arrays(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    waypoints = data["waypoints"]
    joints = np.asarray([item["joint_positions_rad"] for item in waypoints], dtype=float)
    positions = np.asarray([item["position_m"] for item in waypoints], dtype=float)
    orientations = np.asarray([item["orientation_xyzw"] for item in waypoints], dtype=float)
    return joints, positions, orientations


def source_path(direction: int, level: int) -> Path:
    paths = sorted(SOURCE.glob(f"right_waypoints_low_noise_*_dir{direction:03d}_level{level}.json"))
    if len(paths) != 1:
        raise RuntimeError(
            f"expected one source for direction={direction}, level={level}; found {paths}"
        )
    return paths[0]


def tree_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.iterdir() if item.is_file()):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def direction_sources(direction: int) -> tuple[int, int, float]:
    lower = (direction // 45) * 45
    upper = (lower + 45) % 360
    fraction = (direction - lower) / 45.0
    return lower, upper, fraction


def build_candidates(nominal: dict) -> list[dict]:
    source_data = {
        (level, direction): load_json(source_path(direction, level))
        for level in (1, 2, 3)
        for direction in SOURCE_DIRECTIONS
    }
    nominal_joints, nominal_positions, nominal_orientations = arrays(nominal)
    candidates = []
    variant_id = 0
    for level in (1, 2, 3):
        for direction in TARGET_DIRECTIONS:
            variant_id += 1
            lower, upper, fraction = direction_sources(direction)
            lower_joints, lower_positions, lower_orientations = arrays(
                source_data[(level, lower)]
            )
            upper_joints, upper_positions, upper_orientations = arrays(
                source_data[(level, upper)]
            )
            source_joints = (
                (1.0 - fraction) * lower_joints + fraction * upper_joints
            )
            source_positions = (
                (1.0 - fraction) * lower_positions + fraction * upper_positions
            )
            source_orientations = np.asarray(
                [
                    quaternion_slerp(lower, upper, fraction)
                    for lower, upper in zip(lower_orientations, upper_orientations)
                ]
            )

            # Preserve the reviewed low-noise shape while moving its branch
            # interval from source waypoint 453-591 to target waypoint 400-570.
            # Both ends are common nominal anchors, so the new path starts and
            # rejoins continuously without inventing an extra taper profile.
            source_axis = np.arange(len(nominal_joints), dtype=float)
            target_indices = np.arange(
                BRANCH_START_INDEX, FINAL_APPROACH_START_INDEX + 1
            )
            source_coordinates = np.linspace(
                SOURCE_BRANCH_ANCHOR_INDEX,
                SOURCE_FINAL_ANCHOR_INDEX,
                len(target_indices),
            )
            source_joint_delta = source_joints - nominal_joints
            source_position_delta = source_positions - nominal_positions
            source_rotation_delta = np.asarray(
                [
                    quaternion_to_rotvec(
                        quaternion_multiply(quaternion_inverse(reference), varied)
                    )
                    for reference, varied in zip(
                        nominal_orientations, source_orientations
                    )
                ]
            )
            joint_delta = np.column_stack(
                [
                    np.interp(source_coordinates, source_axis, source_joint_delta[:, column])
                    for column in range(source_joint_delta.shape[1])
                ]
            )
            position_delta = np.column_stack(
                [
                    np.interp(
                        source_coordinates, source_axis, source_position_delta[:, column]
                    )
                    for column in range(3)
                ]
            )
            rotation_delta = np.column_stack(
                [
                    np.interp(
                        source_coordinates, source_axis, source_rotation_delta[:, column]
                    )
                    for column in range(3)
                ]
            )

            result = copy.deepcopy(nominal)
            result["start_waypoint"] = START_WAYPOINT
            result["end_waypoint"] = END_WAYPOINT
            result["joint_smoothing_enabled"] = True
            expected_positions = nominal_positions.copy()
            expected_orientations = nominal_orientations.copy()

            for offset, index in enumerate(target_indices):
                desired_joint = nominal_joints[index] + joint_delta[offset]
                desired_position = nominal_positions[index] + position_delta[offset]
                desired_orientation = quaternion_multiply(
                    nominal_orientations[index],
                    rotvec_to_quaternion(rotation_delta[offset]),
                )
                waypoint = result["waypoints"][index]
                waypoint["joint_positions_rad"] = desired_joint.tolist()
                waypoint["gripper_rad"] = float(desired_joint[-1])
                waypoint["position_m"] = desired_position.tolist()
                waypoint["orientation_xyzw"] = desired_orientation.tolist()
                waypoint["name"] = (
                    f"오른팔 400시작 보간 {variant_id:02d} "
                    f"방향{direction:03d} 단계{level} 지점 {index + 1}"
                )
                expected_positions[index] = desired_position
                expected_orientations[index] = desired_orientation

            # The final insertion approach must be byte-for-byte derived from
            # the reviewed nominal path in the supplied low-noise directory.
            for index in range(FINAL_APPROACH_START_INDEX, FINAL_INDEX + 1):
                result["waypoints"][index] = copy.deepcopy(nominal["waypoints"][index])
                expected_positions[index] = nominal_positions[index]
                expected_orientations[index] = nominal_orientations[index]

            # Starting at waypoint 400 exposes an older high-speed segment that
            # violates the UI's continuous gripper sample limit. Match the
            # reviewed insertion segment speed over the complete execution range.
            for index in range(START_WAYPOINT - 1, END_WAYPOINT):
                result["waypoints"][index]["speed_scale"] = SPEED_SCALE

            filename = (
                f"right_waypoints_interp_{variant_id:02d}_"
                f"dir{direction:03d}_level{level}_start400.json"
            )
            candidates.append(
                {
                    "variant_id": variant_id,
                    "direction_deg": direction,
                    "level": level,
                    "lower_source_direction_deg": lower,
                    "upper_source_direction_deg": upper,
                    "direction_interpolation_fraction": fraction,
                    "filename": filename,
                    "data": result,
                    "expected_positions": expected_positions,
                    "expected_orientations": expected_orientations,
                }
            )
    return candidates


def validate_candidate(candidate: dict, nominal: dict) -> tuple[dict, dict]:
    started = time.monotonic()
    imported = api("/api/waypoints/import", candidate["data"])
    if not imported.get("success"):
        raise RuntimeError(f"import failed: {imported}")
    preview = api("/api/actions/preview", {"arm": "right"})
    message = str(preview.get("message", ""))
    if not preview.get("success") or "JOINT_CONTINUOUS" not in message:
        raise RuntimeError(f"preview failed: {preview}")
    state = api("/api/state?arm=right")
    exported = api("/api/waypoints/export?arm=right")
    if len(exported.get("waypoints", [])) != 591:
        raise RuntimeError("UI export did not retain 591 waypoints")
    if exported.get("start_waypoint") != START_WAYPOINT:
        raise RuntimeError("UI export changed start_waypoint")
    if exported.get("end_waypoint") != END_WAYPOINT:
        raise RuntimeError("UI export changed end_waypoint")

    actual_joints, actual_positions, actual_orientations = arrays(exported)
    nominal_joints, nominal_positions, nominal_orientations = arrays(nominal)
    selected = slice(START_WAYPOINT - 1, END_WAYPOINT)
    varied = slice(BRANCH_START_INDEX, FINAL_APPROACH_START_INDEX)
    final_approach = slice(FINAL_APPROACH_START_INDEX, FINAL_INDEX + 1)
    max_joint_step = float(np.abs(np.diff(actual_joints[selected], axis=0)).max())
    fk_position_errors = np.linalg.norm(
        actual_positions[varied] - candidate["expected_positions"][varied], axis=1
    )
    fk_orientation_errors = np.asarray(
        [
            quaternion_angle_deg(actual, expected)
            for actual, expected in zip(
                actual_orientations[varied],
                candidate["expected_orientations"][varied],
            )
        ]
    )
    final_joint_error = float(
        np.abs(actual_joints[final_approach] - nominal_joints[final_approach]).max()
    )
    final_position_error = float(
        np.linalg.norm(
            actual_positions[final_approach] - nominal_positions[final_approach], axis=1
        ).max()
    )
    final_orientation_error = max(
        quaternion_angle_deg(actual, expected)
        for actual, expected in zip(
            actual_orientations[final_approach], nominal_orientations[final_approach]
        )
    )
    source_final_approach_exact = all(
        candidate["data"]["waypoints"][index] == nominal["waypoints"][index]
        for index in range(FINAL_APPROACH_START_INDEX, FINAL_INDEX + 1)
    )
    z_differences = np.diff(actual_positions[453:, 2])
    lateral_offsets = np.linalg.norm(
        actual_positions[varied, :2] - nominal_positions[varied, :2], axis=1
    )
    position_offsets = np.linalg.norm(
        actual_positions[varied] - nominal_positions[varied], axis=1
    )
    first_deviation_offset = np.flatnonzero(position_offsets > 1.0e-8)
    first_deviation_waypoint = (
        BRANCH_START_INDEX + int(first_deviation_offset[0]) + 1
        if len(first_deviation_offset)
        else None
    )
    branch_anchor_position_error = float(
        np.linalg.norm(
            actual_positions[BRANCH_START_INDEX]
            - nominal_positions[BRANCH_START_INDEX]
        )
    )
    trajectory = state.get("trajectory") or {}
    report = {
        "variant_id": candidate["variant_id"],
        "filename": candidate["filename"],
        "generation_method": "circular_direction_interpolation_and_noise_time_remap_400_to_570",
        "direction_deg": candidate["direction_deg"],
        "level": candidate["level"],
        "lower_source_direction_deg": candidate["lower_source_direction_deg"],
        "upper_source_direction_deg": candidate["upper_source_direction_deg"],
        "direction_interpolation_fraction": candidate["direction_interpolation_fraction"],
        "preview": message,
        "trajectory_samples": int(trajectory.get("sample_count", 0)),
        "trajectory_duration_s": float(trajectory.get("duration_s", 0.0)),
        "max_joint_step_rad": max_joint_step,
        "max_fk_position_error_m": float(fk_position_errors.max(initial=0.0)),
        "max_fk_orientation_error_deg": float(
            fk_orientation_errors.max(initial=0.0)
        ),
        "branch_anchor_waypoint": BRANCH_START_INDEX + 1,
        "branch_anchor_position_error_m": branch_anchor_position_error,
        "first_deviation_waypoint": first_deviation_waypoint,
        "max_lateral_offset_mm": float(lateral_offsets.max(initial=0.0) * 1000.0),
        "max_position_offset_mm": float(position_offsets.max(initial=0.0) * 1000.0),
        "final_approach_start_waypoint": FINAL_APPROACH_START_INDEX + 1,
        "final_approach_joint_error_rad": final_joint_error,
        "final_approach_position_error_m": final_position_error,
        "final_approach_orientation_error_deg": final_orientation_error,
        "source_final_approach_exact": source_final_approach_exact,
        "final_approach_preserved": (
            source_final_approach_exact
            and final_joint_error <= 1.0e-6
            and final_position_error <= 1.0e-6
            and final_orientation_error <= 1.0e-3
        ),
        "z_monotonic_from_waypoint_454": bool(np.all(z_differences < 0.0)),
        "ui_publish_enabled": bool(state.get("publish_enabled")),
        "validation_mode": "preview_endpoint_only",
        "generation_wall_time_s": round(time.monotonic() - started, 3),
    }
    report["validation_passed"] = bool(
        report["trajectory_samples"] > 0
        and report["max_joint_step_rad"] <= MAX_JOINT_STEP_RAD
        and report["max_fk_position_error_m"] <= MAX_FK_POSITION_ERROR_M
        and report["max_fk_orientation_error_deg"] <= 0.05
        and report["branch_anchor_position_error_m"] <= 1.0e-6
        and report["first_deviation_waypoint"] is not None
        and report["first_deviation_waypoint"] <= 402
        and report["final_approach_preserved"]
        and report["z_monotonic_from_waypoint_454"]
    )
    if not report["validation_passed"]:
        raise RuntimeError(
            "validation failed: " + json.dumps(report, ensure_ascii=False)
        )
    return exported, report


def metadata(source_hash: str, reports: list[dict]) -> dict:
    return {
        "schema": "ai_worker_waypoint_simulation_report/v3",
        "kind": "interpolated_start400",
        "variant_count": len(reports),
        "all_passed": len(reports) == 30 and all(
            item.get("validation_passed") for item in reports
        ),
        "source_directory": str(SOURCE),
        "source_tree_sha256": source_hash,
        "start_waypoint": START_WAYPOINT,
        "end_waypoint": END_WAYPOINT,
        "interpolated_directions_deg": list(TARGET_DIRECTIONS),
        "levels": [1, 2, 3],
        "branch_anchor_waypoint": BRANCH_START_INDEX + 1,
        "source_noise_anchor_waypoints": [
            SOURCE_BRANCH_ANCHOR_INDEX + 1,
            SOURCE_FINAL_ANCHOR_INDEX + 1,
        ],
        "remapped_noise_waypoints": [
            BRANCH_START_INDEX + 1,
            FINAL_APPROACH_START_INDEX + 1,
        ],
        "fixed_final_approach_waypoints": [FINAL_APPROACH_START_INDEX + 1, END_WAYPOINT],
        "speed_scale": SPEED_SCALE,
        "ui_base": UI_BASE,
        "validation_mode": "preview_endpoint_only",
        "validation_timestamp_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
    }


def write_report(reports: list[dict], source_hash: str) -> None:
    report = {"metadata": metadata(source_hash, reports), "variants": reports}
    (OUTPUT / "simulation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if reports:
        with (OUTPUT / "simulation_report.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
            writer.writeheader()
            writer.writerows(reports)


def write_readme(reports: list[dict], source_hash: str) -> None:
    max_step = max(item["max_joint_step_rad"] for item in reports)
    max_fk_mm = max(item["max_fk_position_error_m"] for item in reports) * 1000.0
    max_fk_deg = max(item["max_fk_orientation_error_deg"] for item in reports)
    text = f"""# Right-arm interpolated trajectories: waypoint 400 to 591

기준 데이터는 `../right_waypoints_diversified_24_v2_low_noise`이며 기존 데이터는 수정하지 않았다.

- 파일 수: 30 (`10방향 × 3단계`)
- 실행 구간: waypoint {START_WAYPOINT}–{END_WAYPOINT}
- 방향 보간: 기존 45도 간격 8방향을 원형 보간하여 36도 간격 10방향 생성
- 새 분기 기준점: waypoint 400 (기준 nominal과 동일)
- 변형 시작: waypoint 401부터
- 노이즈 재매핑: 기존 waypoint 453–591 저노이즈 곡선을 waypoint 400–570 구간으로 시간축 보간
- 변형 구간: waypoint 400–569
- 고정 최종 진입 구간: waypoint 570–591 (기준 nominal과 동일)
- 속도 배율: waypoint 400–591에서 {SPEED_SCALE}
- Waypoint UI 검수: {sum(bool(item['validation_passed']) for item in reports)}/30 (`JOINT_CONTINUOUS`)
- 검수 방식: import → preview → state/export 확인; 실제 실행 API 미호출
- 최대 waypoint 관절 간격: {max_step:.9f} rad (제한: {MAX_JOINT_STEP_RAD:.2f} rad)
- 최대 FK 위치 오차: {max_fk_mm:.6f} mm (제한: {MAX_FK_POSITION_ERROR_M * 1000.0:.3f} mm)
- 최대 FK 자세 오차: {max_fk_deg:.6f} deg
- 최종 진입 구간 보존: {sum(bool(item['final_approach_preserved']) for item in reports)}/30
- 최초 분기 waypoint: {min(item['first_deviation_waypoint'] for item in reports)}–{max(item['first_deviation_waypoint'] for item in reports)}
- 최대 수평 편차 범위: {min(item['max_lateral_offset_mm'] for item in reports):.6f}–{max(item['max_lateral_offset_mm'] for item in reports):.6f} mm
- 삽입 Z 단조성 통과: {sum(bool(item['z_monotonic_from_waypoint_454']) for item in reports)}/30
- 원본 폴더 SHA-256: `{source_hash}`

`end_effector_3d_new_30.png`은 새 30개 경로를, `end_effector_3d_combined_24_plus_30.png`은 기존 24개와 새 30개를 함께 표시한다. UI preview는 IK/FK, 관절 제한, 연속 JOINT trajectory를 검증하지만 mesh collision, self-collision, 주변 물체 충돌은 계산하지 않는다.
"""
    (OUTPUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source_hash = tree_sha256(SOURCE)
    nominal = load_json(NOMINAL_FILE)
    if len(nominal.get("waypoints", [])) != 591:
        raise RuntimeError("nominal file must contain 591 waypoints")
    candidates = build_candidates(nominal)
    if len(candidates) != 30:
        raise RuntimeError("generator did not produce exactly 30 candidates")

    if OUTPUT.exists() and not args.resume:
        raise RuntimeError(f"output already exists: {OUTPUT}; pass --resume")
    OUTPUT.mkdir(parents=False, exist_ok=args.resume)
    nominal_start400 = copy.deepcopy(nominal)
    nominal_start400["start_waypoint"] = START_WAYPOINT
    nominal_start400["end_waypoint"] = END_WAYPOINT
    for index in range(START_WAYPOINT - 1, END_WAYPOINT):
        nominal_start400["waypoints"][index]["speed_scale"] = SPEED_SCALE
    (OUTPUT / "right_waypoints_nominal.json").write_text(
        json.dumps(nominal_start400, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    reports = []
    report_path = OUTPUT / "simulation_report.json"
    if args.resume and report_path.exists():
        reports = load_json(report_path).get("variants", [])
    completed = {
        item["filename"]: item
        for item in reports
        if item.get("validation_passed") is True
    }
    for number, candidate in enumerate(candidates, start=1):
        target = OUTPUT / candidate["filename"]
        if target.exists() and candidate["filename"] in completed:
            print(f"[{number:02d}/30] REUSE {target.name}", flush=True)
            continue
        exported, report = validate_candidate(candidate, nominal)
        # Save the UI's FK-resolved pose fields so later visualization shows
        # what the UI actually validated. Restore the supplied final approach
        # exactly, since that segment is the insertion contract.
        output_data = exported
        for index in range(FINAL_APPROACH_START_INDEX, FINAL_INDEX + 1):
            output_data["waypoints"][index] = copy.deepcopy(
                nominal["waypoints"][index]
            )
        target.write_text(
            json.dumps(output_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        reports = [
            item for item in reports if item.get("filename") != candidate["filename"]
        ]
        reports.append(report)
        reports.sort(key=lambda item: int(item["variant_id"]))
        write_report(reports, source_hash)
        print(
            f"[{number:02d}/30] PASS {target.name} "
            f"samples={report['trajectory_samples']} "
            f"step={report['max_joint_step_rad']:.6f} "
            f"time={report['generation_wall_time_s']:.1f}s",
            flush=True,
        )

    if len(reports) != 30 or not all(item["validation_passed"] for item in reports):
        raise RuntimeError("not all 30 candidates passed validation")
    write_report(reports, source_hash)
    write_readme(reports, source_hash)
    if tree_sha256(SOURCE) != source_hash:
        raise RuntimeError("source directory changed during generation")
    print(f"ALL_PASS 30/30 source_sha256={source_hash}", flush=True)


if __name__ == "__main__":
    main()
