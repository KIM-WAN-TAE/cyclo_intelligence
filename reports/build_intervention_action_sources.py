#!/usr/bin/env python3
"""Build frame-aligned RLT action-source provenance from conversion caches.

The converter cache retains the absolute MCAP log time and the exact state and
action for every source frame.  This utility aligns a filtered LeRobot parquet
back to that cache, then applies the recorded intervention-mode signal using
causal sample-and-hold.  A short leading boundary (at most one signal period)
uses the first recorded mode instead of inventing an unknown source.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import pickle
from pathlib import Path
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory


FORMAT = "cyclo.rlt.frame_action_sources/v1"
INTERVENTION_TOPIC = "/leader/intervention_mode"


def _load_converter_types(repository: Path) -> None:
    for path in (repository, repository / "cyclo_data", repository / "shared", repository / "cyclo_brain"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    # Pickle resolves EpisodeData through this module.
    __import__("cyclo_data.converter.base_converter")


def _parquet_rows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.ParquetFile(path).read(columns=["observation.state", "action"])
    return (
        np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32),
        np.asarray(table.column("action").to_pylist(), dtype=np.float32),
    )


def _cache_candidates(source: Path, state: np.ndarray, action: np.ndarray):
    values = []
    for path in sorted(source.glob(".cyclo_cache/prepared_episode/*.pickle")):
        try:
            with path.open("rb") as stream:
                payload = pickle.load(stream)
            episode = payload["episode"]
            cached_state = np.asarray(episode.observation_state, dtype=np.float32)
            cached_action = np.asarray(episode.action, dtype=np.float32)
            times = np.asarray(episode.grid_log_times_sec, dtype=np.float64)
        except (OSError, KeyError, TypeError, ValueError, pickle.UnpicklingError):
            continue
        if (
            cached_state.ndim != 2
            or cached_action.ndim != 2
            or len(cached_state) < len(state)
            or len(times) != len(cached_state)
            or cached_state.shape[1:] != state.shape[1:]
            or cached_action.shape[1:] != action.shape[1:]
        ):
            continue
        values.append((path, cached_state, cached_action, times))
    if not values:
        raise ValueError(f"No dimension-compatible conversion cache: {source}")
    return values


def _align_rows(
    state: np.ndarray,
    action: np.ndarray,
    cached_state: np.ndarray,
    cached_action: np.ndarray,
    *,
    tolerance: float,
) -> tuple[int, int, int, list[int]] | None:
    candidates: list[list[int]] = []
    positions = np.arange(len(cached_state))
    for row_state, row_action in zip(state, action):
        matched = np.where(
            (np.max(np.abs(cached_state - row_state), axis=1) <= tolerance)
            & (np.max(np.abs(cached_action - row_action), axis=1) <= tolerance)
        )[0].tolist()
        if not matched:
            return None
        candidates.append(matched)

    # Minimize skipped source frames.  This resolves repeated stationary rows
    # in favor of the contiguous alignment supported by their neighbors.
    dynamic = {index: (0, index, [index]) for index in candidates[0]}
    for matched in candidates[1:]:
        next_dynamic = {}
        for index in matched:
            options = [
                (cost + index - previous - 1, -start, previous, path)
                for previous, (cost, start, path) in dynamic.items()
                if previous < index
            ]
            if options:
                cost, negative_start, _previous, path = min(options)
                next_dynamic[index] = (cost, -negative_start, path + [index])
        dynamic = next_dynamic
        if not dynamic:
            return None
    end, (cost, start, path) = min(
        dynamic.items(),
        key=lambda item: (
            item[1][0],
            item[0] - item[1][1],
            -item[1][1],
            item[0],
        ),
    )
    return cost, start, end, path


def _absolute_grid(
    source: Path,
    state: np.ndarray,
    action: np.ndarray,
    *,
    tolerance: float,
) -> tuple[np.ndarray, dict]:
    solutions = []
    for cache_path, cached_state, cached_action, times in _cache_candidates(
        source, state, action
    ):
        aligned = _align_rows(
            state,
            action,
            cached_state,
            cached_action,
            tolerance=tolerance,
        )
        if aligned is None:
            continue
        cost, start, end, indices = aligned
        solutions.append((cost, start, end, cache_path, times[indices]))
    if not solutions:
        raise ValueError(f"LeRobot rows do not match a conversion cache: {source}")
    solutions.sort(key=lambda value: (value[0], value[2] - value[1], -value[1], value[2]))
    best = solutions[0]
    best_rank = (best[0], best[2] - best[1], -best[1], best[2])
    for candidate in solutions[1:]:
        rank = (candidate[0], candidate[2] - candidate[1], -candidate[1], candidate[2])
        if rank != best_rank:
            break
        if not np.array_equal(candidate[4], best[4]):
            raise ValueError(f"Ambiguous absolute frame timeline: {source}")
    return best[4], {
        "cache": str(best[3]),
        "source_start_index": int(best[1]),
        "source_end_index_inclusive": int(best[2]),
        "skipped_source_frames_inside_alignment": int(best[0]),
    }


def _intervention_signal(source: Path) -> list[tuple[float, bool]]:
    files = sorted(source.glob("*.mcap"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one MCAP: {source}")
    values = []
    with files[0].open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(
            topics=[INTERVENTION_TOPIC]
        ):
            values.append((int(message.log_time) / 1e9, bool(decoded.data)))
    values.sort()
    if not values:
        raise ValueError(f"Intervention signal is missing: {source}")
    return values


def _labels(
    grid: np.ndarray,
    signal: list[tuple[float, bool]],
    *,
    maximum_leading_fill_seconds: float,
) -> tuple[list[str], dict]:
    signal_times = [value[0] for value in signal]
    labels = []
    leading_fill = 0
    for timestamp in grid:
        index = bisect.bisect_right(signal_times, float(timestamp)) - 1
        if index < 0:
            gap = signal_times[0] - float(timestamp)
            if gap > maximum_leading_fill_seconds:
                raise ValueError(
                    f"Frame precedes the first intervention sample by {gap:.6f}s"
                )
            enabled = signal[0][1]
            leading_fill += 1
        else:
            enabled = signal[index][1]
        labels.append("human" if enabled else "vla")
    return labels, {
        "leading_boundary_fill_frames": leading_fill,
        "maximum_leading_fill_seconds": float(maximum_leading_fill_seconds),
        "first_frame_minus_first_signal_seconds": float(grid[0] - signal_times[0]),
        "last_frame_minus_last_signal_seconds": float(grid[-1] - signal_times[-1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--alignment-tolerance", type=float, default=1e-5)
    parser.add_argument("--maximum-leading-fill-seconds", type=float, default=0.25)
    parser.add_argument("--require-human-from-episode", type=int)
    args = parser.parse_args()

    dataset = args.dataset.resolve(strict=True)
    repository = args.repository.resolve(strict=True)
    _load_converter_types(repository)
    info = json.loads((dataset / "info.json").read_text(encoding="utf-8"))
    sources = info.get("source_rosbags")
    if not isinstance(sources, list) or len(sources) != int(info["total_episodes"]):
        raise ValueError("Dataset source_rosbags must identify every episode")
    replay_manifest = json.loads(
        (dataset / "rlt/replay_cache/manifest.json").read_text(encoding="utf-8")
    )
    snapshots = replay_manifest["metadata"]["dataset_snapshots"]
    if len(snapshots) != 1:
        raise ValueError("Expected one replay dataset snapshot")

    episodes = {}
    audit = {}
    totals = {"human": 0, "vla": 0, "leading_boundary_fill_frames": 0}
    data_root = dataset / "data/chunk-000"
    for episode_index, source_value in enumerate(sources):
        source = Path(source_value).resolve(strict=True)
        state, action = _parquet_rows(
            data_root / f"episode_{episode_index:06d}.parquet"
        )
        grid, alignment = _absolute_grid(
            source,
            state,
            action,
            tolerance=args.alignment_tolerance,
        )
        labels, boundary = _labels(
            grid,
            _intervention_signal(source),
            maximum_leading_fill_seconds=args.maximum_leading_fill_seconds,
        )
        if (
            args.require_human_from_episode is not None
            and episode_index >= args.require_human_from_episode
            and any(label != "human" for label in labels)
        ):
            raise ValueError(
                f"Episode {episode_index} is not entirely intervention-controlled"
            )
        counts = {label: labels.count(label) for label in ("human", "vla")}
        if sum(counts.values()) != len(state):
            raise ValueError(f"Action-source coverage is incomplete: episode {episode_index}")
        for label, count in counts.items():
            totals[label] += count
        totals["leading_boundary_fill_frames"] += boundary[
            "leading_boundary_fill_frames"
        ]
        episodes[str(episode_index)] = labels
        audit[str(episode_index)] = {
            "source_episode_path": str(source),
            "frame_count": len(labels),
            "action_source_counts": counts,
            "first_frame_log_time_seconds": float(grid[0]),
            "last_frame_log_time_seconds": float(grid[-1]),
            **alignment,
            **boundary,
        }

    payload = {
        "format": FORMAT,
        "dataset_content_fingerprint": snapshots[0]["content_fingerprint"],
        "intervention_topic": INTERVENTION_TOPIC,
        "label_rule": {"true": "human", "false": "vla"},
        "sampling_rule": "causal previous-value hold",
        "leading_boundary_rule": "first recorded value within one publish period",
        "totals": totals,
        "episodes": episodes,
        "audit": audit,
    }
    output = dataset / "rlt/action_sources.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output.parent,
        prefix=output.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, output)
    # The converter/validator services may run under a non-root UID even when
    # this repair utility is invoked from an administrative container shell.
    os.chmod(output, 0o644)
    print(json.dumps({"output": str(output), **totals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
