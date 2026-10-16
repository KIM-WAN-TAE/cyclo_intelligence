#!/usr/bin/env python3
"""Remove unpaired arm command records from a curated MCAP copy.

The two executed-arm topics are one atomic control action.  Recorder arrival
order can occasionally contain a single unmatched record; retaining it would
make a converter combine different control ticks.  This script keeps only
left/right records that can be paired within the converter's 50 ms contract,
then snaps trim boundaries outside complete pairs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml
from mcap.reader import make_reader
from mcap.writer import CompressionType, Writer


LEFT = "/command_source_arbiter/executed/arm_left"
RIGHT = "/command_source_arbiter/executed/arm_right"


def pair_indices(
    left: list[int], right: list[int], tolerance_ns: int
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    pairs: list[tuple[int, int]] = []
    keep_left: set[int] = set()
    keep_right: set[int] = set()
    i = j = 0
    while i < len(left) and j < len(right):
        delta = left[i] - right[j]
        if abs(delta) <= tolerance_ns:
            pairs.append((left[i], right[j]))
            keep_left.add(i)
            keep_right.add(j)
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return pairs, keep_left, keep_right


def rewrite_mcap(
    path: Path, keep_left: set[int], keep_right: set[int]
) -> tuple[int, int]:
    tmp = path.with_name(path.name + ".paired.tmp")
    if tmp.exists():
        tmp.unlink()

    with path.open("rb") as stream:
        reader = make_reader(stream)
        summary = reader.get_summary()
        header = reader.get_header()
        if summary is None:
            raise RuntimeError(f"MCAP summary missing: {path}")
        schemas = list(summary.schemas.values())
        channels = list(summary.channels.values())

    with path.open("rb") as stream:
        metadata_records = list(make_reader(stream).iter_metadata())

    dropped_left = dropped_right = 0
    ordinals = {LEFT: 0, RIGHT: 0}
    with path.open("rb") as source, tmp.open("wb") as destination:
        reader = make_reader(source)
        writer = Writer(destination, compression=CompressionType.ZSTD)
        writer.start(profile=header.profile, library=header.library)
        schema_ids: dict[int, int] = {}
        for schema in sorted(schemas, key=lambda item: item.id):
            schema_ids[schema.id] = writer.register_schema(
                schema.name, schema.encoding, schema.data
            )
        channel_ids: dict[int, int] = {}
        for channel in sorted(channels, key=lambda item: item.id):
            channel_ids[channel.id] = writer.register_channel(
                channel.topic,
                channel.message_encoding,
                schema_ids.get(channel.schema_id, 0),
                dict(channel.metadata),
            )

        for _, channel, message in reader.iter_messages():
            keep = True
            if channel.topic in ordinals:
                ordinal = ordinals[channel.topic]
                ordinals[channel.topic] += 1
                selected = keep_left if channel.topic == LEFT else keep_right
                keep = ordinal in selected
                if not keep:
                    if channel.topic == LEFT:
                        dropped_left += 1
                    else:
                        dropped_right += 1
            if keep:
                writer.add_message(
                    channel_ids[channel.id],
                    int(message.log_time),
                    message.data,
                    int(message.publish_time),
                    int(message.sequence),
                )
        for metadata in metadata_records:
            writer.add_metadata(metadata.name, dict(metadata.metadata))
        writer.finish()
    os.replace(tmp, path)
    return dropped_left, dropped_right


def update_external_metadata(path: Path) -> None:
    metadata_path = path.parent / "metadata.yaml"
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    info = metadata["rosbag2_bagfile_information"]
    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
    if summary is None or summary.statistics is None:
        raise RuntimeError(f"Rewritten MCAP summary missing: {path}")
    stats = summary.statistics
    start_ns = int(stats.message_start_time)
    end_ns = int(stats.message_end_time)
    counts_by_topic = {
        summary.channels[channel_id].topic: int(count)
        for channel_id, count in stats.channel_message_counts.items()
    }
    info["starting_time"]["nanoseconds_since_epoch"] = start_ns
    info["duration"]["nanoseconds"] = end_ns - start_ns
    info["message_count"] = int(stats.message_count)
    for topic_entry in info.get("topics_with_message_count", []):
        topic = topic_entry.get("topic_metadata", {}).get("name")
        topic_entry["message_count"] = counts_by_topic.get(topic, 0)
    info["relative_file_paths"] = [path.name]
    info["files"] = [
        {
            "path": path.name,
            "starting_time": {"nanoseconds_since_epoch": start_ns},
            "duration": {"nanoseconds": end_ns - start_ns},
            "message_count": int(stats.message_count),
        }
    ]
    metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
    )


def snap_trim_boundaries(
    episode_dir: Path, pairs: list[tuple[int, int]], margin_ns: int
) -> tuple[float, float]:
    config_path = episode_dir / "robot_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    desired_start_ns = round(float(config["trim_points"]["start"]["time"]) * 1e9)
    desired_end_ns = round(float(config["trim_points"]["end"]["time"]) * 1e9)
    midpoints = [((left + right) // 2, left, right) for left, right in pairs]
    first = next((item for item in midpoints if item[0] >= desired_start_ns), None)
    last = next(
        (item for item in reversed(midpoints) if item[0] <= desired_end_ns), None
    )
    if first is None or last is None or first[0] > last[0]:
        raise RuntimeError(f"No complete arm pairs inside trim: {episode_dir}")
    start_ns = min(first[1], first[2]) - margin_ns
    end_ns = max(last[1], last[2]) + margin_ns
    config["trim_points"]["start"]["time"] = start_ns / 1e9
    config["trim_points"]["end"]["time"] = end_ns / 1e9
    pairing = config.setdefault("curation", {}).setdefault("action_pairing", {})
    pairing.update(
        {
            "max_pair_skew_ms": 50.0,
            "trim_boundary_margin_ms": margin_ns / 1e6,
            "snapped_start_time": start_ns / 1e9,
            "snapped_end_time": end_ns / 1e9,
        }
    )
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return start_ns / 1e9, end_ns / 1e9


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tolerance-ms", type=float, default=50.0)
    parser.add_argument("--boundary-margin-ms", type=float, default=0.1)
    args = parser.parse_args()
    tolerance_ns = round(args.tolerance_ms * 1e6)
    margin_ns = round(args.boundary_margin_ms * 1e6)
    dataset = args.dataset.resolve()

    manifest_path = dataset / "curation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report_by_episode: dict[int, dict] = {}
    for episode_dir in sorted(
        (path for path in dataset.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    ):
        mcap_files = sorted(episode_dir.glob("*.mcap"))
        if len(mcap_files) != 1:
            raise RuntimeError(f"Expected one MCAP: {episode_dir}")
        path = mcap_files[0]
        timestamps = {LEFT: [], RIGHT: []}
        with path.open("rb") as stream:
            for _, channel, message in make_reader(stream).iter_messages(
                topics=[LEFT, RIGHT]
            ):
                timestamps[channel.topic].append(int(message.log_time))
        pairs, keep_left, keep_right = pair_indices(
            timestamps[LEFT], timestamps[RIGHT], tolerance_ns
        )
        start_time, end_time = snap_trim_boundaries(
            episode_dir, pairs, margin_ns
        )
        dropped_left, dropped_right = rewrite_mcap(path, keep_left, keep_right)
        update_external_metadata(path)
        report = {
            "paired_commands": len(pairs),
            "dropped_unpaired_left": dropped_left,
            "dropped_unpaired_right": dropped_right,
            "max_pair_skew_ms": round(
                max(abs(left - right) for left, right in pairs) / 1e6, 6
            ),
            "snapped_trim_start_time": start_time,
            "snapped_trim_end_time": end_time,
        }
        report_by_episode[int(episode_dir.name)] = report
        info_path = episode_dir / "episode_info.json"
        episode_info = json.loads(info_path.read_text(encoding="utf-8"))
        episode_info.setdefault("curation", {})["action_pairing"] = report
        info_path.write_text(
            json.dumps(episode_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(episode_dir.name, json.dumps(report, sort_keys=True))

    manifest["action_pairing"] = {
        "topics": [LEFT, RIGHT],
        "pair_tolerance_ms": args.tolerance_ms,
        "boundary_margin_ms": args.boundary_margin_ms,
        "episodes": report_by_episode,
        "total_dropped_unpaired_left": sum(
            item["dropped_unpaired_left"] for item in report_by_episode.values()
        ),
        "total_dropped_unpaired_right": sum(
            item["dropped_unpaired_right"] for item in report_by_episode.values()
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
