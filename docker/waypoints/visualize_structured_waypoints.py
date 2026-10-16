#!/usr/bin/env python3
"""Render structured or seeded-random waypoint trajectory summaries."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

# This host has a user-installed NumPy 2.x paired with the distro Matplotlib
# extension built against NumPy 1.x. Prefer the mutually compatible distro
# packages when they are available, while remaining portable elsewhere.
SYSTEM_DIST_PACKAGES = Path("/usr/lib/python3/dist-packages")
if (SYSTEM_DIST_PACKAGES / "matplotlib").is_dir():
    sys.path.insert(0, str(SYSTEM_DIST_PACKAGES))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


VARIANT_PATTERN = re.compile(r".*_dir(?P<direction>\d{3})_level(?P<level>\d+)\.json$")
RANDOM_VARIANT_PATTERN = re.compile(
    r".*_natural_random_(?P<variant>\d{2})_seed(?P<seed>\d+)\.json$"
)
COLORS = {
    0: "#ff0000",
    45: "#ffb000",
    90: "#72ff00",
    135: "#00e83a",
    180: "#00d9d9",
    225: "#064cff",
    270: "#7000ff",
    315: "#ff00d7",
}
LINESTYLES = {1: "-", 2: "--", 3: ":"}
LEVEL_COLORS = {1: "#2c7fb8", 2: "#fdae61", 3: "#d7191c"}

# Python list indexes corresponding to waypoint numbers used in the figure.
ANCHOR_START_INDEX = 452  # waypoint 453
MODIFIED_START_INDEX = 453  # waypoint 454
FINAL_INDEX = 590  # waypoint 591


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def positions_mm(data: dict) -> np.ndarray:
    return np.asarray(
        [waypoint["position_m"] for waypoint in data["waypoints"]], dtype=float
    ) * 1000.0


def load_variants(directory: Path, kind: str) -> list[dict]:
    variants = []
    for path in sorted(directory.glob("*.json")):
        pattern = VARIANT_PATTERN if kind == "low" else RANDOM_VARIANT_PATTERN
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        item = {"path": path, "positions": positions_mm(load_json(path))}
        if kind == "low":
            item.update(
                direction=int(match.group("direction")),
                level=int(match.group("level")),
            )
        else:
            item.update(
                variant_id=int(match.group("variant")),
                seed=int(match.group("seed")),
            )
        variants.append(item)
    if len(variants) != 24:
        raise RuntimeError(
            f"expected 24 {kind} waypoint files in {directory}, found {len(variants)}"
        )
    if kind == "low":
        combinations = {(item["direction"], item["level"]) for item in variants}
        expected = {(direction, level) for level in (1, 2, 3) for direction in COLORS}
        if combinations != expected:
            raise RuntimeError(
                f"direction/level combinations differ from the expected 8 x 3 set: {combinations}"
            )
    elif {item["variant_id"] for item in variants} != set(range(1, 25)):
        raise RuntimeError("seeded-random variant IDs must cover 1 through 24")
    return variants


def variant_style(item: dict, kind: str) -> tuple[str, str]:
    if kind == "low":
        return COLORS[item["direction"]], LINESTYLES[item["level"]]
    variant_id = item["variant_id"]
    color = list(COLORS.values())[(variant_id - 1) % 8]
    linestyle = LINESTYLES[(variant_id - 1) // 8 + 1]
    return color, linestyle


def load_report(directory: Path) -> tuple[dict, list[dict]]:
    report = load_json(directory / "simulation_report.json")
    variants = report.get("variants", [])
    if len(variants) != 24:
        raise RuntimeError(f"expected 24 report entries, found {len(variants)}")
    return report.get("metadata", {}), variants


def representative(values: list[float], tolerance: float = 1.0e-9) -> str:
    low = min(values)
    high = max(values)
    if math.isclose(low, high, abs_tol=tolerance):
        if float(low).is_integer():
            return f"{int(low):,}"
        return f"{low:.4f}"
    return f"{low:,.4f}-{high:,.4f}"


def render(directory: Path, output: Path, title: str | None) -> None:
    nominal_path = directory / "right_waypoints_nominal.json"
    if not nominal_path.exists():
        raise FileNotFoundError(nominal_path)
    nominal_data = load_json(nominal_path)
    nominal = positions_mm(nominal_data)
    metadata, reports = load_report(directory)
    kind = str(metadata.get("kind", ""))
    if kind not in {"low", "random"}:
        raise RuntimeError(f"unsupported trajectory kind in report metadata: {kind!r}")
    variants = load_variants(directory, kind)
    if title is None:
        title = (
            "24 Low-Noise Drill-Insertion Trajectories"
            if kind == "low"
            else "24 Natural-Random Drill-Insertion Trajectories"
        )

    waypoint_numbers = np.arange(ANCHOR_START_INDEX + 1, FINAL_INDEX + 2)
    progress = (waypoint_numbers - waypoint_numbers[0]) / (
        waypoint_numbers[-1] - waypoint_numbers[0]
    )

    intended_amplitudes = {}
    intended_tilts = {}
    if kind == "low":
        for item in reports:
            intended_amplitudes[int(item["level"])] = float(item["intended_amplitude_mm"])
            intended_tilts[int(item["level"])] = float(item["intended_tilt_deg"])

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "lines.linewidth": 1.55,
        }
    )
    figure = plt.figure(figsize=(16, 11), dpi=190, constrained_layout=True)
    grid = figure.add_gridspec(
        2,
        2,
        width_ratios=(1.7, 1.0),
        height_ratios=(1.0, 1.0),
    )
    figure.suptitle(title, fontsize=20, fontweight="bold")

    axis_3d = figure.add_subplot(grid[0, 0], projection="3d")
    axis_xy = figure.add_subplot(grid[0, 1])
    axis_envelope = figure.add_subplot(grid[1, 0])
    axis_info = figure.add_subplot(grid[1, 1])
    axis_info.axis("off")

    path_slice = slice(ANCHOR_START_INDEX, FINAL_INDEX + 1)
    endpoint = nominal[FINAL_INDEX]
    nominal_relative = nominal[path_slice] - endpoint
    axis_3d.plot(
        nominal_relative[:, 0],
        nominal_relative[:, 1],
        nominal_relative[:, 2],
        color="black",
        linewidth=1.8,
        alpha=0.85,
        label="Nominal",
    )
    for item in variants:
        relative = item["positions"][path_slice] - endpoint
        color, linestyle = variant_style(item, kind)
        axis_3d.plot(
            relative[:, 0],
            relative[:, 1],
            relative[:, 2],
            color=color,
            linestyle=linestyle,
            alpha=0.9,
        )
    axis_3d.scatter([0.0], [0.0], [0.0], marker="x", color="black", s=42, linewidth=1.8)
    axis_3d.set_title("3D paths relative to waypoint 591")
    axis_3d.set_xlabel("X offset [mm]")
    axis_3d.set_ylabel("Y offset [mm]")
    axis_3d.set_zlabel("Z offset [mm]")
    axis_3d.view_init(elev=25, azim=-53)
    axis_3d.grid(True, alpha=0.4)

    deviation_slice = slice(ANCHOR_START_INDEX, FINAL_INDEX + 1)
    maximum_deviation = 0.0
    for item in variants:
        deviations = item["positions"][deviation_slice, :2] - nominal[deviation_slice, :2]
        color, linestyle = variant_style(item, kind)
        maximum_deviation = max(maximum_deviation, float(np.abs(deviations).max()))
        axis_xy.plot(
            deviations[:, 0],
            deviations[:, 1],
            color=color,
            linestyle=linestyle,
            alpha=0.9,
        )
    xy_limit = math.ceil((maximum_deviation + 0.02) * 10.0) / 10.0
    axis_xy.axhline(0.0, color="0.5", linewidth=0.8, alpha=0.45)
    axis_xy.axvline(0.0, color="0.5", linewidth=0.8, alpha=0.45)
    axis_xy.set_xlim(-xy_limit, xy_limit)
    axis_xy.set_ylim(-xy_limit, xy_limit)
    axis_xy.set_aspect("equal", adjustable="box")
    axis_xy.set_title("Lateral deviation from nominal path")
    axis_xy.set_xlabel("Delta X [mm]")
    axis_xy.set_ylabel("Delta Y [mm]")
    axis_xy.grid(True, alpha=0.3)

    if kind == "low":
        for level in (1, 2, 3):
            amplitude = intended_amplitudes[level]
            tilt = intended_tilts[level]
            envelope = amplitude * np.sin(np.pi * progress) ** 2
            axis_envelope.plot(
                waypoint_numbers,
                envelope,
                color=LEVEL_COLORS[level],
                linewidth=2.0,
                label=f"Level {level}: max {amplitude:.2f} mm / {tilt:.3f} deg",
            )
        axis_envelope.set_title("Error envelope along waypoint index")
        axis_envelope.legend(loc="upper right", framealpha=0.9)
    else:
        for item in variants:
            deviations = item["positions"][deviation_slice, :2] - nominal[deviation_slice, :2]
            lateral_error = np.linalg.norm(deviations, axis=1)
            color, linestyle = variant_style(item, kind)
            axis_envelope.plot(
                waypoint_numbers,
                lateral_error,
                color=color,
                linestyle=linestyle,
                alpha=0.9,
            )
        axis_envelope.set_title("Lateral error along waypoint index")
    axis_envelope.set_xlim(waypoint_numbers[0], waypoint_numbers[-1])
    axis_envelope.set_ylim(bottom=0.0)
    axis_envelope.set_xlabel("Waypoint")
    axis_envelope.set_ylabel("Lateral deviation [mm]")
    axis_envelope.grid(True, alpha=0.3)

    if kind == "low":
        direction_handles = [
            Line2D([0], [0], color=COLORS[direction], linewidth=2.0, label=f"{direction} deg")
            for direction in COLORS
        ]
        level_handles = [
            Line2D(
                [0],
                [0],
                color="black",
                linestyle=LINESTYLES[level],
                linewidth=1.8,
                label=f"Level {level}",
            )
            for level in (1, 2, 3)
        ]
        coding_handles = direction_handles + level_handles
        coding_title = "Direction / magnitude coding"
        coding_columns = 2
    else:
        coding_handles = []
        for item in variants:
            color, linestyle = variant_style(item, kind)
            coding_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.8,
                    label=f"Path {item['variant_id']:02d}",
                )
            )
        coding_title = "Trajectory ID coding"
        coding_columns = 3
    axis_info.legend(
        handles=coding_handles,
        loc="upper left",
        ncol=coding_columns,
        title=coding_title,
        frameon=False,
        borderaxespad=0.0,
        columnspacing=1.5,
        handlelength=2.0,
        fontsize=9.0 if kind == "random" else 10.0,
    )

    preview_passed = sum(bool(item.get("validation_passed")) for item in reports)
    z_monotonic = sum(bool(item.get("z_monotonic")) for item in reports)
    pose_preserved = sum(bool(item.get("final_pose_preserved")) for item in reports)
    samples = representative([float(item["trajectory_samples"]) for item in reports])
    duration_mean = float(np.mean([float(item["trajectory_duration_s"]) for item in reports]))
    max_joint_step = max(float(item["max_joint_step_rad"]) for item in reports)
    max_fk_position_mm = max(float(item["max_fk_position_error_m"]) for item in reports) * 1000.0
    speed_scales = {
        float(waypoint["speed_scale"])
        for waypoint in nominal_data["waypoints"][MODIFIED_START_INDEX : FINAL_INDEX + 1]
    }
    speed_scale = (
        f"{next(iter(speed_scales)):.2f}"
        if len(speed_scales) == 1
        else representative(sorted(speed_scales))
    )
    all_joint_continuous = all(
        "JOINT_CONTINUOUS" in str(item.get("preview", "")) for item in reports
    )
    common_summary = (
        "Validation summary\n\n"
        f"{preview_passed} / {len(reports)} previews passed "
        f"{'JOINT_CONTINUOUS' if all_joint_continuous else 'validation'}\n"
        f"{'8 directions x 3 magnitude levels' if kind == 'low' else '24 seeded smooth-irregular variants'}\n"
        "Waypoints varied: 454-590\n"
        f"Waypoint 591 pose: {'fixed exactly' if pose_preserved == len(reports) else f'{pose_preserved}/{len(reports)} fixed'}\n"
        f"Z motion: {'monotonic for every path' if z_monotonic == len(reports) else f'{z_monotonic}/{len(reports)} monotonic'}\n"
        f"Speed scale: {speed_scale}\n"
        f"Preview: {samples} samples, ~{duration_mean:.3f} s each\n"
        f"Max waypoint joint step: {max_joint_step:.6f} rad\n"
        "Planner limit: 0.050000 rad\n"
        f"Max FK position error: {max_fk_position_mm:.4f} mm\n\n"
    )
    if kind == "low":
        method_summary = (
            "Noise envelope: sin^2(pi*s)\n"
            "Amplitude: 50% of source structured set\n"
            "Zero at both anchors, maximum near waypoint 522."
        )
    else:
        lateral_peaks = [float(item["max_lateral_offset_mm"]) for item in reports]
        max_second_difference = max(
            float(item["max_lateral_second_difference_mm"]) for item in reports
        )
        extrema = [int(item["lateral_local_extrema_count"]) for item in reports]
        knots = [int(item["control_knot_count"]) for item in reports]
        method_summary = (
            f"Lateral peak range: {min(lateral_peaks):.3f}-{max(lateral_peaks):.3f} mm\n"
            f"Max lateral 2nd difference: {max_second_difference:.6f} mm\n"
            f"Local extrema per path: {min(extrema)}-{max(extrema)}\n"
            f"Control knots per path: {min(knots)}-{max(knots)}\n"
            "Noise model: seeded low-pass curves with endpoint taper."
        )
    summary = common_summary + method_summary
    axis_info.text(
        0.0,
        0.45,
        summary,
        transform=axis_info.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.75", "facecolor": "#f8f8f8", "edgecolor": "#cccccc"},
    )

    if not bool(metadata.get("all_passed", False)):
        figure.text(0.99, 0.01, "WARNING: report metadata is not all_passed", ha="right", color="red")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    figure.savefig(temporary, format="png", dpi=190)
    plt.close(figure)
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing nominal, variants, and report")
    parser.add_argument(
        "--output",
        type=Path,
        help="output PNG path (default: DIRECTORY/trajectory_visualization.png)",
    )
    parser.add_argument(
        "--title",
        help="figure title (default is selected from report metadata)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    directory = args.directory.resolve()
    output = args.output.resolve() if args.output else directory / "trajectory_visualization.png"
    render(directory, output, args.title)
    print(output)


if __name__ == "__main__":
    main()
