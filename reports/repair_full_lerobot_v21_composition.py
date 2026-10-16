#!/usr/bin/env python3
"""Repair a v2.1 composition by preserving an existing prefix dataset.

The target is assumed to already contain all episode indices. Episodes before
``cutoff`` are replaced byte-for-byte from ``prefix``. Later episode parquet
files keep their samples but receive contiguous global frame indices.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def episode_file(root: Path, kind: str, episode_index: int, suffix: str) -> Path:
    return root / kind / "chunk-000" / f"episode_{episode_index:06d}{suffix}"


def copy_prefix_files(prefix: Path, target: Path, cutoff: int) -> None:
    for episode_index in range(cutoff):
        src = episode_file(prefix, "data", episode_index, ".parquet")
        dst = episode_file(target, "data", episode_index, ".parquet")
        shutil.copy2(src, dst)

        for src_video in (prefix / "videos" / "chunk-000").glob(
            f"*/episode_{episode_index:06d}.mp4"
        ):
            dst_video = target / "videos" / "chunk-000" / src_video.parent.name / src_video.name
            dst_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_video, dst_video)

        for kind, suffix in (("annotations", ".json"),):
            src_sidecar = episode_file(prefix, kind, episode_index, suffix)
            dst_sidecar = episode_file(target, kind, episode_index, suffix)
            if src_sidecar.exists():
                dst_sidecar.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_sidecar, dst_sidecar)

        src_rlt = prefix / "rlt" / f"episode_{episode_index:06d}"
        dst_rlt = target / "rlt" / f"episode_{episode_index:06d}"
        if src_rlt.exists():
            if dst_rlt.exists():
                shutil.rmtree(dst_rlt)
            shutil.copytree(src_rlt, dst_rlt)


def replace_column(table: pa.Table, name: str, values: pa.Array) -> pa.Table:
    return table.set_column(table.schema.get_field_index(name), name, values)


def rewrite_later_indices(target: Path, cutoff: int, start_index: int) -> tuple[int, dict[int, int]]:
    next_index = start_index
    lengths: dict[int, int] = {}
    episode_paths = sorted((target / "data" / "chunk-000").glob("episode_*.parquet"))
    for path in episode_paths:
        episode_index = int(path.stem.split("_")[-1])
        table = pq.read_table(path)
        lengths[episode_index] = table.num_rows
        if episode_index < cutoff:
            continue
        indices = pa.array(range(next_index, next_index + table.num_rows), type=pa.int64())
        table = replace_column(table, "index", indices)
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)
        next_index += table.num_rows
    return next_index, lengths


def merge_frame_reuse(prefix: Path, target: Path, cutoff: int) -> None:
    prefix_path = prefix / "meta" / "frame_reuse.parquet"
    target_path = target / "meta" / "frame_reuse.parquet"
    if not prefix_path.exists() or not target_path.exists():
        return
    left = pq.read_table(prefix_path)
    right = pq.read_table(target_path)
    right = right.filter(pc.greater_equal(right["episode_index"], pa.scalar(cutoff)))
    combined = pa.concat_tables([left, right])
    pq.write_table(combined, target_path, compression="zstd")


def update_metadata(prefix: Path, target: Path, cutoff: int, total_frames: int, lengths: dict[int, int]) -> None:
    prefix_episodes = read_jsonl(prefix / "meta" / "episodes.jsonl")
    target_episodes = read_jsonl(target / "meta" / "episodes.jsonl")
    episodes = [row for row in prefix_episodes if row["episode_index"] < cutoff]
    episodes += [row for row in target_episodes if row["episode_index"] >= cutoff]
    episodes.sort(key=lambda row: row["episode_index"])
    for row in episodes:
        assert row["length"] == lengths[row["episode_index"]], row
    write_jsonl(target / "meta" / "episodes.jsonl", episodes)

    prefix_stats = read_jsonl(prefix / "meta" / "episodes_stats.jsonl")
    target_stats = read_jsonl(target / "meta" / "episodes_stats.jsonl")
    stats = [row for row in prefix_stats if row["episode_index"] < cutoff]
    next_index = sum(lengths[index] for index in range(cutoff))
    for row in sorted(
        (item for item in target_stats if item["episode_index"] >= cutoff),
        key=lambda item: item["episode_index"],
    ):
        length = lengths[row["episode_index"]]
        values = row["stats"]["index"]
        values["min"] = [next_index]
        values["max"] = [next_index + length - 1]
        values["mean"] = [next_index + (length - 1) / 2]
        values["std"] = [math.sqrt((length * length - 1) / 12)]
        values["count"] = [length]
        stats.append(row)
        next_index += length
    assert next_index == total_frames
    write_jsonl(target / "meta" / "episodes_stats.jsonl", stats)

    info_path = target / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] = len(episodes)
    info["total_frames"] = total_frames
    info["total_videos"] = len(episodes) * 3
    info["splits"] = {"train": f"0:{len(episodes)}"}
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")

    root_info_path = target / "info.json"
    root_info = json.loads(root_info_path.read_text())
    for key in ("total_episodes", "total_frames", "total_videos", "splits"):
        root_info[key] = info[key]
    root_info["composition"] = {
        "episodes_0_29": str(prefix),
        "episodes_30_42": "paired full-duration failure recordings",
        "episodes_43_53": "intervention-motion-trimmed success recordings",
    }
    root_info_path.write_text(json.dumps(root_info, ensure_ascii=False, indent=2) + "\n")


def validate(target: Path, expected_episodes: int) -> dict:
    info = json.loads((target / "meta" / "info.json").read_text())
    episode_rows = read_jsonl(target / "meta" / "episodes.jsonl")
    stats_rows = read_jsonl(target / "meta" / "episodes_stats.jsonl")
    assert len(episode_rows) == expected_episodes
    assert len(stats_rows) == expected_episodes
    assert [row["episode_index"] for row in episode_rows] == list(range(expected_episodes))

    expected_global_index = 0
    success_indices: list[int] = []
    failures: list[int] = []
    row_counts: dict[str, int] = {}
    for episode_index in range(expected_episodes):
        path = episode_file(target, "data", episode_index, ".parquet")
        table = pq.read_table(path)
        row_counts[str(episode_index)] = table.num_rows
        assert table.num_rows == episode_rows[episode_index]["length"]
        assert table.column("episode_index").to_pylist() == [episode_index] * table.num_rows
        index_values = table.column("index").to_numpy()
        assert np.array_equal(index_values, np.arange(expected_global_index, expected_global_index + table.num_rows))
        expected_global_index += table.num_rows
        action = np.asarray(table.column("action").to_pylist(), dtype=np.float32)
        state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
        assert action.shape == (table.num_rows, 16)
        assert state.shape == (table.num_rows, 22)
        assert np.isfinite(action).all() and np.isfinite(state).all()
        success_values = set(table.column("episode_success").to_pylist())
        assert len(success_values) == 1
        (success,) = success_values
        (success_indices if success else failures).append(episode_index)
        videos = list((target / "videos" / "chunk-000").glob(f"*/episode_{episode_index:06d}.mp4"))
        assert len(videos) == 3, (episode_index, videos)
        for video in videos:
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-count_frames",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=nb_read_frames",
                    "-of", "default=nokey=1:noprint_wrappers=1",
                    str(video),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            assert int(probe.stdout.strip()) == table.num_rows, (
                episode_index, video, probe.stdout, table.num_rows
            )

    assert expected_global_index == info["total_frames"]
    expected_success = [0, 10, 11, *range(13, 27), *range(43, 54)]
    assert success_indices == expected_success, success_indices
    assert info["total_episodes"] == expected_episodes
    assert info["total_videos"] == expected_episodes * 3
    return {
        "status": "passed",
        "total_episodes": expected_episodes,
        "total_frames": expected_global_index,
        "total_videos": expected_episodes * 3,
        "fps": info["fps"],
        "state_dimension": 22,
        "action_dimension": 16,
        "success_episodes": success_indices,
        "failure_episodes": failures,
        "row_counts": row_counts,
        "checks": [
            "contiguous episode indices",
            "contiguous global frame indices",
            "episode metadata lengths match parquet",
            "finite 22D observation state and 16D action",
            "success/failure labels match source curation",
            "three video files exist per episode and frame counts match parquet",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--cutoff", type=int, default=30)
    args = parser.parse_args()

    prefix_info = json.loads((args.prefix / "meta" / "info.json").read_text())
    assert prefix_info["total_episodes"] == args.cutoff
    copy_prefix_files(args.prefix, args.target, args.cutoff)
    prefix_frames = prefix_info["total_frames"]
    total_frames, lengths = rewrite_later_indices(args.target, args.cutoff, prefix_frames)
    merge_frame_reuse(args.prefix, args.target, args.cutoff)
    update_metadata(args.prefix, args.target, args.cutoff, total_frames, lengths)
    report = validate(args.target, expected_episodes=len(lengths))
    (args.target / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
