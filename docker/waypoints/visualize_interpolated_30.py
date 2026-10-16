#!/usr/bin/env python3
"""Render new-only and combined 3D end-effector waypoint plots."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


SYSTEM_DIST_PACKAGES = Path("/usr/lib/python3/dist-packages")
if (SYSTEM_DIST_PACKAGES / "matplotlib").is_dir():
    sys.path.insert(0, str(SYSTEM_DIST_PACKAGES))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
NEW_ROOT = ROOT / "right_waypoints_interpolated_30_start400"
OLD_ROOT = ROOT / "right_waypoints_diversified_24_v2_low_noise"
NEW_PATTERN = re.compile(
    r"right_waypoints_interp_(?P<id>\d{2})_dir(?P<direction>\d{3})_"
    r"level(?P<level>\d)_start400\.json"
)
OLD_PATTERN = re.compile(r"right_waypoints_low_noise_.*\.json")
START_INDEX = 399  # waypoint 400
OLD_START_INDEX = 457  # waypoint 458
FINAL_APPROACH_INDEX = 569  # waypoint 570
FINAL_INDEX = 590  # waypoint 591
LEVEL_COLORS = {1: "#2c7fb8", 2: "#fdae61", 3: "#d7191c"}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def positions_mm(path: Path) -> np.ndarray:
    data = load_json(path)
    return np.asarray(
        [waypoint["position_m"] for waypoint in data["waypoints"]], dtype=float
    ) * 1000.0


def new_paths() -> list[dict]:
    paths = []
    for path in sorted(NEW_ROOT.glob("right_waypoints_interp_*.json")):
        match = NEW_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        data = load_json(path)
        paths.append(
            {
                "path": path,
                "positions": np.asarray(
                    [waypoint["position_m"] for waypoint in data["waypoints"]],
                    dtype=float,
                ) * 1000.0,
                "start_waypoint": int(data["start_waypoint"]),
                "variant_id": int(match.group("id")),
                "direction": int(match.group("direction")),
                "level": int(match.group("level")),
            }
        )
    if len(paths) != 30:
        raise RuntimeError(f"expected 30 new paths, found {len(paths)}")
    return paths


def old_paths() -> list[dict]:
    paths = []
    for path in sorted(OLD_ROOT.glob("right_waypoints_low_noise_*.json")):
        if OLD_PATTERN.fullmatch(path.name) is None:
            continue
        data = load_json(path)
        paths.append(
            {
                "path": path,
                "positions": np.asarray(
                    [waypoint["position_m"] for waypoint in data["waypoints"]],
                    dtype=float,
                ) * 1000.0,
                "start_waypoint": int(data["start_waypoint"]),
            }
        )
    if len(paths) != 24:
        raise RuntimeError(f"expected 24 existing paths, found {len(paths)}")
    return paths


def configure_3d(axis, title: str) -> None:
    axis.set_title(title, fontsize=14, fontweight="bold")
    axis.set_xlabel("Absolute X [mm]")
    axis.set_ylabel("Absolute Y [mm]")
    axis.set_zlabel("Absolute Z [mm]")
    axis.view_init(elev=24, azim=-54)
    axis.grid(True, alpha=0.32)


def save_figure(figure, output: Path) -> None:
    temporary = output.with_name(f".{output.name}.tmp")
    figure.savefig(temporary, format="png", dpi=210, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(output)


def render_new(paths: list[dict], nominal: np.ndarray) -> Path:
    figure = plt.figure(figsize=(17, 8.5), constrained_layout=True)
    figure.suptitle(
        "30 Validated End-Effector Paths: Waypoint 400 to 591",
        fontsize=20,
        fontweight="bold",
    )
    full = figure.add_subplot(1, 2, 1, projection="3d")
    approach = figure.add_subplot(1, 2, 2, projection="3d")
    for item in paths:
        color = LEVEL_COLORS[item["level"]]
        full.plot(
            item["positions"][START_INDEX : FINAL_INDEX + 1, 0],
            item["positions"][START_INDEX : FINAL_INDEX + 1, 1],
            item["positions"][START_INDEX : FINAL_INDEX + 1, 2],
            color=color,
            alpha=0.56,
            linewidth=1.15,
        )
        approach.plot(
            item["positions"][START_INDEX : FINAL_APPROACH_INDEX + 1, 0],
            item["positions"][START_INDEX : FINAL_APPROACH_INDEX + 1, 1],
            item["positions"][START_INDEX : FINAL_APPROACH_INDEX + 1, 2],
            color=color,
            alpha=0.62,
            linewidth=1.2,
        )
    for axis, stop in (
        (full, FINAL_INDEX + 1),
        (approach, FINAL_APPROACH_INDEX + 1),
    ):
        axis.plot(
            nominal[START_INDEX:stop, 0],
            nominal[START_INDEX:stop, 1],
            nominal[START_INDEX:stop, 2],
            color="black",
            linewidth=2.0,
            label="Reference nominal",
        )
    full.scatter(
        [nominal[FINAL_INDEX, 0]],
        [nominal[FINAL_INDEX, 1]],
        [nominal[FINAL_INDEX, 2]],
        marker="x",
        color="black",
        s=46,
    )
    for axis in (full, approach):
        axis.scatter(
            [nominal[START_INDEX, 0]],
            [nominal[START_INDEX, 1]],
            [nominal[START_INDEX, 2]],
            color="#00a65a",
            s=40,
        )
    approach.scatter(
        [nominal[FINAL_APPROACH_INDEX, 0]],
        [nominal[FINAL_APPROACH_INDEX, 1]],
        [nominal[FINAL_APPROACH_INDEX, 2]],
        color="#7a3db8",
        s=40,
    )
    full.scatter(
        [nominal[START_INDEX, 0]],
        [nominal[START_INDEX, 1]],
        [nominal[START_INDEX, 2]],
        color="#00a65a",
        s=40,
        label="Waypoint 400",
    )
    configure_3d(full, "Full execution path (400-591)")
    configure_3d(approach, "Tilted branches before rejoin (400-570)")
    legend = [
        Line2D([0], [0], color="black", linewidth=2, label="Reference nominal"),
        *[
            Line2D(
                [0], [0], color=LEVEL_COLORS[level], linewidth=2, label=f"Level {level} (10 directions)"
            )
            for level in (1, 2, 3)
        ],
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#00a65a", label="Waypoint 400"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7a3db8", label="Fixed path starts (570)"),
    ]
    figure.legend(handles=legend, loc="lower center", ncol=6, frameon=False)
    output = NEW_ROOT / "end_effector_3d_new_30.png"
    save_figure(figure, output)
    return output


def render_combined(
    new: list[dict], existing: list[dict], nominal: np.ndarray
) -> Path:
    figure = plt.figure(figsize=(17, 8.5), constrained_layout=True)
    figure.suptitle(
        "Executed End-Effector Paths: Previous Start 458 vs New Start 400",
        fontsize=20,
        fontweight="bold",
    )
    full = figure.add_subplot(1, 2, 1, projection="3d")
    starts = figure.add_subplot(1, 2, 2, projection="3d")
    comparison_stop = 520  # exclusive Python index; includes waypoint 520
    for item in existing:
        start = item["start_waypoint"] - 1
        for axis, stop in ((full, FINAL_INDEX + 1), (starts, comparison_stop)):
            axis.plot(
                item["positions"][start:stop, 0],
                item["positions"][start:stop, 1],
                item["positions"][start:stop, 2],
                color="#777777",
                alpha=0.38,
                linewidth=1.0,
                linestyle="--",
            )
        starts.scatter(
            [item["positions"][start, 0]],
            [item["positions"][start, 1]],
            [item["positions"][start, 2]],
            color="#8e44ad",
            s=18,
            alpha=0.55,
        )
    for item in new:
        color = LEVEL_COLORS[item["level"]]
        start = item["start_waypoint"] - 1
        for axis, stop in ((full, FINAL_INDEX + 1), (starts, comparison_stop)):
            axis.plot(
                item["positions"][start:stop, 0],
                item["positions"][start:stop, 1],
                item["positions"][start:stop, 2],
                color=color,
                alpha=0.62,
                linewidth=1.1,
            )
        starts.scatter(
            [item["positions"][start, 0]],
            [item["positions"][start, 1]],
            [item["positions"][start, 2]],
            color="#00a65a",
            s=18,
            alpha=0.55,
        )
    full.plot(
        nominal[START_INDEX : FINAL_INDEX + 1, 0],
        nominal[START_INDEX : FINAL_INDEX + 1, 1],
        nominal[START_INDEX : FINAL_INDEX + 1, 2],
        color="black",
        linewidth=1.8,
    )
    full.scatter(
        [nominal[FINAL_INDEX, 0]],
        [nominal[FINAL_INDEX, 1]],
        [nominal[FINAL_INDEX, 2]],
        marker="x",
        color="black",
        s=46,
    )
    starts.plot(
        nominal[START_INDEX:comparison_stop, 0],
        nominal[START_INDEX:comparison_stop, 1],
        nominal[START_INDEX:comparison_stop, 2],
        color="black",
        linewidth=1.8,
    )
    configure_3d(full, "Actual execution ranges (old 458-591 / new 400-591)")
    configure_3d(starts, "Different starts and convergence (to waypoint 520)")
    legend = [
        Line2D([0], [0], color="#777777", linestyle="--", label="Previous 24: start 458"),
        Line2D([0], [0], color="black", linewidth=2, label="Reference nominal"),
        *[
            Line2D([0], [0], color=LEVEL_COLORS[level], linewidth=2, label=f"New level {level}")
            for level in (1, 2, 3)
        ],
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="#8e44ad",
            label="Previous start points (458)",
        ),
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="#00a65a",
            label="New start point (400)",
        ),
    ]
    figure.legend(handles=legend, loc="lower center", ncol=7, frameon=False)
    output = NEW_ROOT / "end_effector_3d_combined_24_plus_30.png"
    save_figure(figure, output)
    return output


def main() -> None:
    report = load_json(NEW_ROOT / "simulation_report.json")
    if report.get("metadata", {}).get("all_passed") is not True:
        raise RuntimeError("new trajectory validation report is not all_passed")
    nominal = positions_mm(NEW_ROOT / "right_waypoints_nominal.json")
    new = new_paths()
    existing = old_paths()
    outputs = [render_new(new, nominal), render_combined(new, existing, nominal)]
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
