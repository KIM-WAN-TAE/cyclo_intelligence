#!/usr/bin/env python3
"""Append a validated, physically trimmed episode batch to an existing result."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _numeric_dirs(root: Path) -> list[int]:
    return sorted(
        int(path.name)
        for path in root.iterdir()
        if path.is_dir() and path.name.isdigit()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--increment", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    target = args.target.resolve()
    increment = args.increment.resolve()
    for path in (source, target, increment):
        if not path.is_dir():
            raise FileNotFoundError(path)

    target_manifest_path = target / "curation_manifest.json"
    increment_manifest_path = increment / "curation_manifest.json"
    target_manifest = json.loads(target_manifest_path.read_text(encoding="utf-8"))
    increment_manifest = json.loads(
        increment_manifest_path.read_text(encoding="utf-8")
    )
    target_validation = json.loads(
        (target / "validation_report.json").read_text(encoding="utf-8")
    )
    increment_validation = json.loads(
        (increment / "validation_report.json").read_text(encoding="utf-8")
    )
    if target_manifest.get("materialization", {}).get("status") != "passed":
        raise RuntimeError("existing target materialization is not validated")
    if increment_manifest.get("materialization", {}).get("status") != "passed":
        raise RuntimeError("increment materialization is not validated")
    if target_validation.get("status") != "passed":
        raise RuntimeError("existing target validation is not passed")
    if increment_validation.get("status") != "passed":
        raise RuntimeError("increment validation is not passed")

    existing_indices = _numeric_dirs(target)
    added_indices = _numeric_dirs(increment)
    if not existing_indices or not added_indices:
        raise RuntimeError("existing or increment episode set is empty")
    if set(existing_indices) & set(added_indices):
        raise RuntimeError("existing and increment episode sets overlap")
    expected_added = list(range(max(existing_indices) + 1, max(added_indices) + 1))
    if added_indices != expected_added:
        raise RuntimeError(
            f"increment is not contiguous: expected={expected_added}, got={added_indices}"
        )

    existing_before = {
        index: _tree_digest(target / str(index)) for index in existing_indices
    }
    stage = target / ".increment_append_stage"
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir()
    try:
        for index in added_indices:
            source_episode = increment / str(index)
            staged_episode = stage / str(index)
            shutil.copytree(source_episode, staged_episode, copy_function=shutil.copy2)
            if _tree_digest(source_episode) != _tree_digest(staged_episode):
                raise RuntimeError(f"staged episode checksum mismatch: {index}")

        for index in added_indices:
            (stage / str(index)).replace(target / str(index))

        existing_after = {
            index: _tree_digest(target / str(index)) for index in existing_indices
        }
        if existing_before != existing_after:
            raise RuntimeError("existing episodes changed during append")

        combined_indices = existing_indices + added_indices
        for index in combined_indices:
            source_mcap = source / str(index) / f"{index}_0.mcap"
            target_mcap = target / str(index) / f"{index}_0.mcap"
            if _sha256(source_mcap) != _sha256(target_mcap):
                raise RuntimeError(f"MCAP checksum mismatch: episode {index}")

        combined_episodes = (
            target_manifest["episodes"] + increment_manifest["episodes"]
        )
        combined_episodes.sort(key=lambda item: int(item["source_episode_index"]))
        for episode in combined_episodes:
            episode["output_episode_index"] = int(episode["source_episode_index"])

        combined_cameras = (
            target_validation["per_camera"] + increment_validation["per_camera"]
        )
        combined_cameras.sort(
            key=lambda item: (int(item["episode"]), str(item["camera"]))
        )
        validated_at = datetime.now(timezone.utc).isoformat()
        total_input = sum(int(item["input_frames"]) for item in combined_cameras)
        total_output = sum(
            int(item["output_video_frames"]) for item in combined_cameras
        )

        target_manifest["episodes"] = combined_episodes
        target_manifest["selected_complete_episode_indices"] = combined_indices
        target_manifest["ignored_incomplete_episode_indices"] = sorted(
            set(_numeric_dirs(source)) - set(combined_indices)
        )
        target_manifest["updated_at"] = validated_at
        target_manifest.setdefault("incremental_extensions", []).append(
            {
                "appended_at": validated_at,
                "episode_indices": added_indices,
                "episodes": len(added_indices),
            }
        )
        target_manifest["materialization"].update(
            {
                "status": "passed",
                "materialized_at": validated_at,
                "camera_streams": len(combined_cameras),
                "total_input_frames": total_input,
                "total_output_frames": total_output,
            }
        )
        _write_json(target_manifest_path, target_manifest)

        combined_validation = dict(target_validation)
        combined_validation.update(
            {
                "status": "passed",
                "validated_at": validated_at,
                "episodes": len(combined_indices),
                "camera_streams": len(combined_cameras),
                "source_sha256_unchanged": True,
                "curated_mcap_sha256_unchanged": True,
                "mcap_rewritten": False,
                "total_input_frames": total_input,
                "total_output_frames": total_output,
                "total_removed_frames": total_input - total_output,
                "per_camera": combined_cameras,
                "last_increment": {
                    "episode_indices": added_indices,
                    "episodes": len(added_indices),
                },
            }
        )
        _write_json(target / "validation_report.json", combined_validation)
        print(json.dumps(combined_validation, ensure_ascii=False, sort_keys=True))
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
