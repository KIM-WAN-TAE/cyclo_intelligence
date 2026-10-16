#!/usr/bin/env python3
"""Copy an episode range and remove only unpaired atomic arm commands."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from mcap.reader import make_reader

from repair_paired_arm_commands import (
    LEFT,
    RIGHT,
    pair_indices,
    rewrite_mcap,
    update_external_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--tolerance-ms", type=float, default=50.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    args.output.mkdir(parents=True)

    tolerance_ns = round(args.tolerance_ms * 1e6)
    reports: dict[int, dict] = {}
    for episode_index in range(args.start, args.end + 1):
        source_episode = args.source / str(episode_index)
        output_episode = args.output / str(episode_index)
        shutil.copytree(source_episode, output_episode, symlinks=False)
        mcap_files = sorted(output_episode.glob("*.mcap"))
        if len(mcap_files) != 1:
            raise RuntimeError(f"Expected one MCAP: {output_episode}")
        mcap_path = mcap_files[0]
        timestamps = {LEFT: [], RIGHT: []}
        with mcap_path.open("rb") as stream:
            for _, channel, message in make_reader(stream).iter_messages(
                topics=[LEFT, RIGHT]
            ):
                timestamps[channel.topic].append(int(message.log_time))
        pairs, keep_left, keep_right = pair_indices(
            timestamps[LEFT], timestamps[RIGHT], tolerance_ns
        )
        dropped_left, dropped_right = rewrite_mcap(
            mcap_path, keep_left, keep_right
        )
        update_external_metadata(mcap_path)
        report = {
            "paired_commands": len(pairs),
            "dropped_unpaired_left": dropped_left,
            "dropped_unpaired_right": dropped_right,
            "max_pair_skew_ms": round(
                max(abs(left - right) for left, right in pairs) / 1e6, 6
            ),
        }
        reports[episode_index] = report
        info_path = output_episode / "episode_info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["source_episode_index"] = episode_index
        info["curation"] = {
            "format": "cyclo.atomic_arm_pairing/v1",
            "source": str(source_episode),
            "trimmed": False,
            "action_pairing": report,
        }
        info_path.write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(episode_index, json.dumps(report, sort_keys=True))

    manifest = {
        "format": "cyclo.atomic_arm_pairing_curation/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve()),
        "source_untouched": True,
        "episode_indices": list(range(args.start, args.end + 1)),
        "trimmed": False,
        "pair_tolerance_ms": args.tolerance_ms,
        "total_dropped_unpaired_left": sum(
            item["dropped_unpaired_left"] for item in reports.values()
        ),
        "total_dropped_unpaired_right": sum(
            item["dropped_unpaired_right"] for item in reports.values()
        ),
        "episodes": reports,
    }
    (args.output / "curation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
