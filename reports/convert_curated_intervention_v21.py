#!/usr/bin/env python3
"""Convert the curated F2 intervention dataset with the 22D/16D contract."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from cyclo_data.converter.to_lerobot_v21 import (
    ConversionConfig,
    RosbagToLerobotConverter,
)


ARM_ACTION_TOPICS = [
    "/command_source_arbiter/executed/arm_left",
    "/command_source_arbiter/executed/arm_right",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-config", type=str, required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()

    bags = sorted(
        (
            path
            for path in args.input_dir.iterdir()
            if path.is_dir() and path.name.isdigit()
        ),
        key=lambda path: int(path.name),
    )
    if not bags:
        raise RuntimeError(f"No episode directories: {args.input_dir}")

    os.environ.setdefault("CYCLO_X264_SPEED_PROFILE", "fast")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    config = ConversionConfig(
        repo_id=args.repo_id,
        output_dir=args.output,
        fps=15,
        robot_type="f2",
        robot_config_path=args.robot_config,
        selected_action_topics=ARM_ACTION_TOPICS,
        source_rosbags=[str(path) for path in bags],
        apply_trim=True,
        apply_exclude_regions=True,
    )
    converter = RosbagToLerobotConverter(config, logging.getLogger(__name__))
    if not converter.convert_multiple_rosbags(bags):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
