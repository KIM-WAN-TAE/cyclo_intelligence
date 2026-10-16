#!/usr/bin/env python3
"""Convert a full episode range, replacing matching episodes with curated copies."""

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


class FullDatasetConverter(RosbagToLerobotConverter):
    """Normalize ordinary single-task episodes to one subtask annotation.

    Trim-aware replacement episodes intentionally bypass the archived-segment
    reader and therefore arrive without ``subtask_segments``.  The original
    recordings represent the same one-task schema but carry a one-item segment
    array.  Normalizing the empty side to one item makes that equivalent schema
    explicit before the base writer validates it.
    """

    def prepare_episodes_for_writing(self, episodes_data):
        for episode in episodes_data:
            if episode.subtask_segments:
                continue
            instruction = (
                episode.tasks[0] if episode.tasks else "default_task"
            )
            end_time = float(episode.timestamps[-1]) if episode.timestamps else 0.0
            episode.subtask_segments = [
                {
                    "subtask_index": 0,
                    "sub_task_instruction": instruction,
                    "frame_duration": [0.0, end_time],
                }
            ]
            episode.subtask_instructions = [instruction]
            episode.subtask_indices = [0] * int(episode.length)
        return super().prepare_episodes_for_writing(episodes_data)


def numeric_episode_dirs(root: Path) -> dict[int, Path]:
    return {
        int(path.name): path
        for path in root.iterdir()
        if path.is_dir() and path.name.isdigit()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-input-dir", type=Path, required=True)
    parser.add_argument(
        "--replacement-input-dir",
        type=Path,
        action="append",
        required=True,
        help="May be supplied more than once; later directories win.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-config", type=str, required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()

    episodes = numeric_episode_dirs(args.base_input_dir)
    replacements: dict[int, Path] = {}
    for replacement_root in args.replacement_input_dir:
        replacements.update(numeric_episode_dirs(replacement_root))
    episodes.update(replacements)
    indices = sorted(episodes)
    if not indices or indices != list(range(indices[-1] + 1)):
        raise RuntimeError(f"Episode indices must be contiguous from zero: {indices}")
    bags = [episodes[index] for index in indices]

    os.environ.setdefault("CYCLO_X264_SPEED_PROFILE", "fast")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(__name__)
    logger.info(
        "Converting %d full-dataset episodes; replacements=%s",
        len(bags),
        sorted(replacements),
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
    converter = FullDatasetConverter(config, logger)
    if not converter.convert_multiple_rosbags(bags):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
