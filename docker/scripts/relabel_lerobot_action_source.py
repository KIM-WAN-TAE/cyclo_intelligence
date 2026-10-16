#!/usr/bin/env python3
"""Copy a LeRobot v2.1 dataset and set one action_source on every frame."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


ALLOWED_SOURCES = ("human", "vla", "mlp")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _rewrite_parquet(path: Path, source: str) -> int:
    table = pq.read_table(path)
    column_index = table.schema.get_field_index("action_source")
    if column_index < 0:
        raise ValueError(f"Parquet has no action_source column: {path}")
    field = table.schema.field(column_index)
    replacement = pa.array([source] * table.num_rows, type=field.type)
    rewritten = table.set_column(column_index, field, replacement)
    compression = "snappy"
    metadata = pq.ParquetFile(path).metadata
    if metadata.num_row_groups and metadata.row_group(0).num_columns:
        compression = metadata.row_group(0).column(0).compression.lower()
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        pq.write_table(rewritten, temporary, compression=compression)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return table.num_rows


def relabel_dataset(source_root: Path, output_root: Path, action_source: str) -> dict:
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().absolute()
    if action_source not in ALLOWED_SOURCES:
        raise ValueError(f"action_source must be one of {ALLOWED_SOURCES}")
    if not source_root.is_dir() or source_root.is_symlink():
        raise ValueError(f"Source must be a regular dataset directory: {source_root}")
    if output_root.exists() or output_root.is_symlink():
        raise ValueError(f"Output already exists: {output_root}")
    source_info_path = source_root / "meta" / "info.json"
    source_info = json.loads(source_info_path.read_text(encoding="utf-8"))
    if source_info.get("codebase_version") != "v2.1":
        raise ValueError("Only LeRobot v2.1 datasets are supported")

    shutil.copytree(source_root, output_root, ignore=shutil.ignore_patterns("rlt"))
    parquet_paths = sorted((output_root / "data").rglob("*.parquet"))
    if not parquet_paths:
        raise ValueError("Dataset has no episode parquet files")

    frame_count = sum(_rewrite_parquet(path, action_source) for path in parquet_paths)
    expected_frames = int(source_info.get("total_frames", -1))
    if frame_count != expected_frames:
        raise ValueError(
            f"Rewritten frame count {frame_count} disagrees with metadata {expected_frames}"
        )

    root_info_path = output_root / "info.json"
    root_info = json.loads(root_info_path.read_text(encoding="utf-8"))
    conversion = root_info.setdefault("conversion_config", {})
    conversion["constant_action_source"] = action_source
    conversion["action_source_override"] = {
        "source_dataset": str(source_root),
        "scope": "all_frames",
        "frame_count": frame_count,
    }
    conversion["output_dataset_name"] = output_root.name
    _write_json(root_info_path, root_info)

    manifest = {
        "format": "cyclo.lerobot.action_source_override/v1",
        "source_dataset": str(source_root),
        "output_dataset": str(output_root),
        "action_source": action_source,
        "scope": "all_frames",
        "episode_count": len(parquet_paths),
        "frame_count": frame_count,
        "source_info_sha256": _sha256(source_root / "info.json"),
    }
    _write_json(output_root / "meta" / "action_source_override.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--action-source", choices=ALLOWED_SOURCES, required=True)
    args = parser.parse_args()
    print(json.dumps(
        relabel_dataset(args.source, args.output, args.action_source),
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
