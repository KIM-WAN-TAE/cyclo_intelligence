#!/usr/bin/env python3
"""Insert and UI-preview-validate a straight bridge to the low-noise endpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import generate_low_irregular_waypoints as generator


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "right_waypoints_diversified_24_v2_low_noise"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_endpoint(waypoint: dict) -> dict:
    return {
        key: waypoint[key]
        for key in (
            "joint_positions_rad",
            "gripper_rad",
            "position_m",
            "orientation_xyzw",
        )
    }


def write_reports(output: Path, reports: list[dict], metadata: dict) -> None:
    (output / "simulation_report.json").write_text(
        json.dumps({"metadata": metadata, "variants": reports}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    if reports:
        with (output / "simulation_report.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
            writer.writeheader()
            writer.writerows(reports)


def validate(original: dict, repaired: dict, filename: str) -> dict:
    started = time.monotonic()
    imported = generator.api("/api/waypoints/import", repaired)
    if not imported.get("success"):
        raise RuntimeError(f"{filename}: import failed: {imported}")
    preview = generator.api("/api/actions/preview", {"arm": "right"})
    if not preview.get("success") or "JOINT_CONTINUOUS" not in preview.get("message", ""):
        raise RuntimeError(f"{filename}: preview failed: {preview}")
    state = generator.api("/api/state?arm=right")
    exported = generator.api("/api/waypoints/export?arm=right")
    if len(exported.get("waypoints", [])) != 604:
        raise RuntimeError(f"{filename}: UI export waypoint count is not 604")

    stored_joints, stored_positions, _ = generator.waypoint_arrays(repaired)
    ui_joints, ui_positions, _ = generator.waypoint_arrays(exported)
    bridge = stored_positions[589:]
    ui_bridge = ui_positions[589:]
    stored_line = np.linspace(bridge[0], bridge[-1], len(bridge))
    ui_line = np.linspace(ui_bridge[0], ui_bridge[-1], len(ui_bridge))
    stored_steps = np.linalg.norm(np.diff(bridge, axis=0), axis=1)
    ui_steps = np.linalg.norm(np.diff(ui_bridge, axis=0), axis=1)
    trajectory = state.get("trajectory") or {}

    endpoint_preserved = numeric_endpoint(repaired["waypoints"][-1]) == numeric_endpoint(
        original["waypoints"][-1]
    )
    report = {
        "filename": filename,
        "preview": preview["message"],
        "trajectory_samples": int(trajectory.get("sample_count", 0)),
        "trajectory_duration_s": float(trajectory.get("duration_s", 0.0)),
        "waypoint_count_before": len(original["waypoints"]),
        "waypoint_count_after": len(repaired["waypoints"]),
        "inserted_waypoint_count": 13,
        "start_waypoint": repaired.get("start_waypoint"),
        "end_waypoint": repaired.get("end_waypoint"),
        "endpoint_preserved": endpoint_preserved,
        "stored_bridge_max_line_error_mm": float(
            np.linalg.norm(bridge - stored_line, axis=1).max() * 1000.0
        ),
        "stored_bridge_step_mm_min": float(stored_steps.min() * 1000.0),
        "stored_bridge_step_mm_max": float(stored_steps.max() * 1000.0),
        "ui_fk_bridge_max_line_error_mm": float(
            np.linalg.norm(ui_bridge - ui_line, axis=1).max() * 1000.0
        ),
        "ui_fk_bridge_step_mm_min": float(ui_steps.min() * 1000.0),
        "ui_fk_bridge_step_mm_max": float(ui_steps.max() * 1000.0),
        "max_joint_step_rad_458_to_604": float(
            np.abs(np.diff(ui_joints[457:], axis=0)).max()
        ),
        "ui_publish_enabled": bool(state.get("publish_enabled")),
        "validation_mode": "preview_only_no_execute_api",
        "validation_wall_time_s": round(time.monotonic() - started, 3),
    }
    report["validation_passed"] = bool(
        report["trajectory_samples"] > 0
        and endpoint_preserved
        and report["stored_bridge_max_line_error_mm"] <= 1.0e-9
        and report["ui_fk_bridge_max_line_error_mm"] <= 0.15
        and report["max_joint_step_rad_458_to_604"] <= 0.05
    )
    if not report["validation_passed"]:
        raise RuntimeError(json.dumps(report, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source_files = sorted(args.input.glob("right_waypoints_low_noise_*.json"))
    if len(source_files) != 24:
        raise RuntimeError(f"expected 24 variants, found {len(source_files)}")
    nominal_original = generator.load_json(args.input / "right_waypoints_nominal.json")
    nominal_repaired = generator.insert_linear_endpoint_bridge(nominal_original)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "right_waypoints_nominal.json").write_text(
        json.dumps(nominal_repaired, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "schema": "waypoint_endpoint_bridge_validation/v1",
        "source_backup": str(args.input.resolve()),
        "source_nominal_sha256": file_sha256(args.input / "right_waypoints_nominal.json"),
        "bridge_start_waypoint": 590,
        "endpoint_waypoint_before": 591,
        "endpoint_waypoint_after": 604,
        "bridge_segment_count": 14,
        "inserted_waypoint_count": 13,
        "validation_mode": "AI Worker Waypoint UI preview only; execute API not called",
        "variant_count": 0,
        "all_passed": False,
    }
    reports: list[dict] = []
    output_files: list[Path] = []
    for index, source_path in enumerate(source_files, start=1):
        original = generator.load_json(source_path)
        repaired = generator.insert_linear_endpoint_bridge(original)
        report = validate(original, repaired, source_path.name)
        output_path = args.output / source_path.name
        output_path.write_text(
            json.dumps(repaired, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        reports.append(report)
        output_files.append(output_path)
        metadata["variant_count"] = len(reports)
        metadata["all_passed"] = all(r["validation_passed"] for r in reports)
        metadata["validation_timestamp_utc"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        )
        write_reports(args.output, reports, metadata)
        print(
            f"[{index:02d}/24] PASS {source_path.name} "
            f"stored={report['stored_bridge_step_mm_min']:.6f}mm "
            f"ui_line_error={report['ui_fk_bridge_max_line_error_mm']:.6f}mm",
            flush=True,
        )

    generator.draw_visualization(
        args.output,
        output_files,
        nominal_repaired,
        "Low-noise variants with straight endpoint bridge (waypoint 590-604)",
    )
    readme = f"""# Right-arm low-noise waypoints (24 variants)

현재 데이터셋의 기존 waypoint 591 최종점을 그대로 유지하면서 waypoint 590과 최종점 사이를 직선 보간했다.

- 파일 수: 24개 + nominal 1개
- 기존 waypoint 1–590: 변경 없음
- 기존 waypoint 591 최종점: 새 waypoint 604로 이동하며 수치 보존
- 추가 waypoint: 13개
- 직선 구간: waypoint 590–604, 총 14개 동일 간격
- 실행 구간: waypoint 458–604
- 저장 좌표 기준 직선 이탈 최댓값: {max(r['stored_bridge_max_line_error_mm'] for r in reports):.12f} mm
- UI FK 기준 직선 이탈 최댓값: {max(r['ui_fk_bridge_max_line_error_mm'] for r in reports):.6f} mm
- Waypoint UI preview 검수: 24/24 `JOINT_CONTINUOUS`
- 검수 방식: 실행 API를 호출하지 않은 preview 전용
- 원본 백업: `{args.input.resolve()}`

파일별 수치는 `simulation_report.json`과 `simulation_report.csv`, 궤적 비교는 `trajectory_visualization.png`에서 확인할 수 있다.
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print("ALL_PASS 24/24", flush=True)


if __name__ == "__main__":
    main()
