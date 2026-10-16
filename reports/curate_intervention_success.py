#!/usr/bin/env python3
"""Build a non-destructive, intervention-only ROSbag curation view.

Successful episodes at or after ``--min-episode`` are selected.  For each
episode, the kept interval starts shortly before the first meaningful arm
command after intervention mode becomes true and ends shortly after the last
meaningful arm command while intervention mode is still true.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory


INTERVENTION_TOPIC = "/leader/intervention_mode"
ACTION_TOPICS = (
    "/command_source_arbiter/executed/arm_left",
    "/command_source_arbiter/executed/arm_right",
)


@dataclass
class Cut:
    source_episode_index: int
    source_duration_sec: float
    intervention_on_sec: float
    first_motion_sec: float
    last_motion_sec: float
    intervention_off_sec: float
    trim_start_sec: float
    trim_end_sec: float
    trim_start_frame: int
    trim_end_frame: int
    kept_frames_at_target_fps: int
    kept_duration_sec: float
    removed_prefix_sec: float
    removed_suffix_sec: float


def _read_cut(
    mcap_path: Path,
    episode_index: int,
    fps: int,
    command_delta_threshold: float,
    context_sec: float,
) -> tuple[Cut, int]:
    actions: dict[str, list[tuple[float, np.ndarray]]] = {
        topic: [] for topic in ACTION_TOPICS
    }
    intervention: list[tuple[float, bool]] = []

    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        summary = reader.get_summary()
        if summary is None or summary.statistics is None:
            raise RuntimeError(f"MCAP summary is missing: {mcap_path}")
        start_ns = int(summary.statistics.message_start_time)
        end_ns = int(summary.statistics.message_end_time)

        for _, channel, message, decoded in reader.iter_decoded_messages(
            topics=[*ACTION_TOPICS, INTERVENTION_TOPIC]
        ):
            relative_sec = (int(message.log_time) - start_ns) / 1e9
            if channel.topic == INTERVENTION_TOPIC:
                intervention.append((relative_sec, bool(decoded.data)))
            elif channel.topic in actions and decoded.points:
                positions = np.asarray(decoded.points[0].positions, dtype=np.float64)
                actions[channel.topic].append((relative_sec, positions))

    on_candidates = [t for t, enabled in intervention if enabled]
    if not on_candidates:
        raise RuntimeError(f"No intervention=true message: {mcap_path}")
    intervention_on = min(on_candidates)
    off_candidates = [
        t for t, enabled in intervention if not enabled and t > intervention_on
    ]
    duration = (end_ns - start_ns) / 1e9
    intervention_off = min(off_candidates) if off_candidates else duration

    motion_times: list[float] = []
    for samples in actions.values():
        for (_, previous), (timestamp, current) in zip(samples, samples[1:]):
            if not (intervention_on <= timestamp <= intervention_off):
                continue
            if previous.shape != current.shape or current.size == 0:
                continue
            if float(np.max(np.abs(current - previous))) > command_delta_threshold:
                motion_times.append(timestamp)

    if not motion_times:
        raise RuntimeError(f"No arm motion found during intervention: {mcap_path}")

    first_motion = min(motion_times)
    last_motion = max(motion_times)
    start_frame = max(
        math.floor(intervention_on * fps),
        math.floor((first_motion - context_sec) * fps),
    )
    end_frame = min(
        math.floor(intervention_off * fps),
        math.ceil((last_motion + context_sec) * fps),
    )
    if end_frame <= start_frame:
        raise RuntimeError(f"Invalid trim interval for episode {episode_index}")

    trim_start = start_frame / fps
    trim_end = end_frame / fps
    kept_frames = end_frame - start_frame + 1
    return (
        Cut(
            source_episode_index=episode_index,
            source_duration_sec=round(duration, 9),
            intervention_on_sec=round(intervention_on, 9),
            first_motion_sec=round(first_motion, 9),
            last_motion_sec=round(last_motion, 9),
            intervention_off_sec=round(intervention_off, 9),
            trim_start_sec=round(trim_start, 9),
            trim_end_sec=round(trim_end, 9),
            trim_start_frame=start_frame,
            trim_end_frame=end_frame,
            kept_frames_at_target_fps=kept_frames,
            kept_duration_sec=round(trim_end - trim_start, 9),
            removed_prefix_sec=round(trim_start, 9),
            removed_suffix_sec=round(max(0.0, duration - trim_end), 9),
        ),
        start_ns,
    )


def _write_episode_config(
    episode_dir: Path,
    cut: Cut,
    source_start_ns: int,
    fps: int,
    command_delta_threshold: float,
    context_sec: float,
) -> None:
    start_abs = source_start_ns / 1e9 + cut.trim_start_sec
    end_abs = source_start_ns / 1e9 + cut.trim_end_sec
    config = {
        "trim_points": {
            "start": {
                "frame": cut.trim_start_frame,
                "time": start_abs,
                "relative_time": cut.trim_start_sec,
            },
            "end": {
                "frame": cut.trim_end_frame,
                "time": end_abs,
                "relative_time": cut.trim_end_sec,
            },
        },
        "curation": {
            "format": "cyclo.intervention_success_trim/v1",
            "source_episode_index": cut.source_episode_index,
            "target_fps": fps,
            "command_delta_threshold_rad": command_delta_threshold,
            "motion_context_sec": context_sec,
            "selection": "episode_success=true and episode_index>=min_episode",
            "interval": "first-to-last meaningful arm motion inside intervention=true",
        },
    }
    (episode_dir / "robot_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    info_path = episode_dir / "episode_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["source_episode_index"] = cut.source_episode_index
    info["curation"] = config["curation"] | {
        "trim_start_sec": cut.trim_start_sec,
        "trim_end_sec": cut.trim_end_sec,
        "trim_start_frame": cut.trim_start_frame,
        "trim_end_frame": cut.trim_end_frame,
    }
    # A one-item ``segments`` array makes the converter route this ordinary
    # episode through its archived-subtask path, which intentionally ignores
    # top-level trim points.  Keep the original segment provenance in the
    # curation block and clear ``segments`` so the normal trim-aware path is
    # used.
    info["curation"]["source_segments"] = info.get("segments", [])
    info["curation"]["trimmed_duration_sec"] = cut.kept_duration_sec
    info["segments"] = []
    info_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _frame_at(video: Path, time_sec: float) -> np.ndarray | None:
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
        ok, frame = capture.read()
        return frame if ok else None
    finally:
        capture.release()


def _contact_sheet(source: Path, cuts: list[Cut], output: Path) -> None:
    labels_and_times = (
        ("mode_on", lambda cut: cut.intervention_on_sec),
        ("trim_start", lambda cut: cut.trim_start_sec),
        ("first_motion", lambda cut: cut.first_motion_sec),
        ("last_motion", lambda cut: cut.last_motion_sec),
        ("trim_end", lambda cut: cut.trim_end_sec),
        ("mode_off", lambda cut: cut.intervention_off_sec),
    )
    cell_w, cell_h = 320, 190
    rows: list[np.ndarray] = []
    for cut in cuts:
        video_candidates = sorted(
            (source / str(cut.source_episode_index) / "videos").glob(
                "*/cam_head.mp4"
            )
        )
        if not video_candidates:
            continue
        cells: list[np.ndarray] = []
        for label, time_fn in labels_and_times:
            timestamp = float(time_fn(cut))
            frame = _frame_at(video_candidates[0], timestamp)
            if frame is None:
                frame = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            else:
                frame = cv2.resize(frame, (cell_w, cell_h))
            cv2.rectangle(frame, (0, 0), (cell_w, 36), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"ep{cut.source_episode_index} {label} {timestamp:.2f}s",
                (7, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cells.append(frame)
        rows.append(np.hstack(cells))
    if rows:
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), np.vstack(rows)):
            raise RuntimeError(f"Failed to write contact sheet: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-episode", type=int, default=30)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--command-delta-threshold", type=float, default=5e-4)
    parser.add_argument("--context-sec", type=float, default=0.5)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    candidates: list[tuple[int, Path]] = []
    for episode_dir in source.iterdir():
        if not episode_dir.is_dir() or not episode_dir.name.isdigit():
            continue
        episode_index = int(episode_dir.name)
        if episode_index < args.min_episode:
            continue
        info_path = episode_dir / "episode_info.json"
        if not info_path.exists():
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("episode_success") is True:
            candidates.append((episode_index, episode_dir))
    candidates.sort()
    if not candidates:
        raise RuntimeError("No successful episodes matched the selection")

    analyses: list[tuple[Cut, int, Path]] = []
    for episode_index, episode_dir in candidates:
        mcap_files = sorted(episode_dir.glob("*.mcap"))
        if len(mcap_files) != 1:
            raise RuntimeError(
                f"Expected one MCAP for episode {episode_index}, got {mcap_files}"
            )
        cut, start_ns = _read_cut(
            mcap_files[0],
            episode_index,
            args.fps,
            args.command_delta_threshold,
            args.context_sec,
        )
        analyses.append((cut, start_ns, episode_dir))

    output.mkdir(parents=True)
    cuts: list[Cut] = []
    for cut, start_ns, episode_dir in analyses:
        destination = output / episode_dir.name
        shutil.copytree(episode_dir, destination, symlinks=False)
        _write_episode_config(
            destination,
            cut,
            start_ns,
            args.fps,
            args.command_delta_threshold,
            args.context_sec,
        )
        cuts.append(cut)

    manifest = {
        "format": "cyclo.intervention_success_curation/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "output": str(output),
        "source_untouched": True,
        "selection": {
            "minimum_episode_index_inclusive": args.min_episode,
            "episode_success": True,
            "selected_source_episode_indices": [
                cut.source_episode_index for cut in cuts
            ],
        },
        "trim_rule": {
            "intervention_topic": INTERVENTION_TOPIC,
            "action_topics": list(ACTION_TOPICS),
            "target_fps": args.fps,
            "meaningful_command_delta_threshold_rad": (
                args.command_delta_threshold
            ),
            "context_before_first_motion_sec": args.context_sec,
            "context_after_last_motion_sec": args.context_sec,
        },
        "totals": {
            "episodes": len(cuts),
            "estimated_frames_at_target_fps": sum(
                cut.kept_frames_at_target_fps for cut in cuts
            ),
            "kept_duration_sec": round(sum(cut.kept_duration_sec for cut in cuts), 9),
            "removed_prefix_sec": round(
                sum(cut.removed_prefix_sec for cut in cuts), 9
            ),
            "removed_suffix_sec": round(
                sum(cut.removed_suffix_sec for cut in cuts), 9
            ),
        },
        "episodes": [asdict(cut) for cut in cuts],
    }
    (output / "curation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _contact_sheet(source, cuts, output / "curation_contact_sheet.jpg")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
