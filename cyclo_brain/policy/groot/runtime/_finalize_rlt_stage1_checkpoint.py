from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import torch

from cyclo_brain.algorithm.common import atomic_json_save
from cyclo_brain.algorithm.rl.rlt import (
    RLTokenAutoencoder,
    RLTokenConfig,
    RLTokenStage1Config,
    RLTokenStage1Trainer,
)


SOURCE_ROOT = Path(
    "/workspace/checkpoint/rlt/stage1/steps_010000_7709ee5e0400"
)
OUTPUT_ROOT = Path("/workspace/checkpoint/rlt/stage1")
EXPECTED_COMPLETED_STEPS = 5_000
TRAINING_BATCH_SIZE = 16


def main() -> None:
    source_checkpoint = SOURCE_ROOT / "training_state/rlt_stage1.pt"
    cache_manifest_path = SOURCE_ROOT / "feature_cache/manifest.json"
    if source_checkpoint.is_symlink() or not source_checkpoint.is_file():
        raise RuntimeError(f"Source checkpoint is missing: {source_checkpoint}")
    if cache_manifest_path.is_symlink() or not cache_manifest_path.is_file():
        raise RuntimeError(f"Feature-cache manifest is missing: {cache_manifest_path}")

    checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "cyclo_brain.rlt.stage1/v1":
        raise RuntimeError("Stage 1 checkpoint format is invalid")
    completed_steps = checkpoint.get("completed_steps")
    if completed_steps != EXPECTED_COMPLETED_STEPS:
        raise RuntimeError(
            f"Expected {EXPECTED_COMPLETED_STEPS} completed steps, got {completed_steps}"
        )

    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if cache_manifest.get("format") != "cyclo.groot.rlt.stage1_feature_cache/v1":
        raise RuntimeError("Stage 1 feature-cache manifest format is invalid")
    dataset_roots = cache_manifest.get("dataset_roots")
    groot_checkpoint = cache_manifest.get("groot_checkpoint")
    if (
        not isinstance(dataset_roots, list)
        or not dataset_roots
        or not all(isinstance(value, str) and Path(value).is_absolute() for value in dataset_roots)
        or not isinstance(groot_checkpoint, str)
        or not Path(groot_checkpoint).is_absolute()
    ):
        raise RuntimeError("Stage 1 feature-cache provenance is invalid")

    representation = checkpoint.get("representation_contract")
    if not isinstance(representation, dict):
        raise RuntimeError("Stage 1 representation contract is missing")
    if cache_manifest.get("policy_weight_fingerprint") != representation.get(
        "policy_weight_fingerprint"
    ):
        raise RuntimeError("Stage 1 checkpoint and feature-cache provenance disagree")

    job_id = uuid.uuid4().hex
    final_root = OUTPUT_ROOT / f"steps_{completed_steps:07d}_{job_id[:12]}"
    if final_root.exists():
        raise RuntimeError(f"Finalized output already exists: {final_root}")

    temporary_root = Path(tempfile.mkdtemp(prefix=".finalizing_", dir=OUTPUT_ROOT))
    try:
        training_state_dir = temporary_root / "training_state"
        artifacts_dir = temporary_root / "artifacts"
        training_state_dir.mkdir()
        artifacts_dir.mkdir()
        exported_checkpoint = training_state_dir / "rlt_stage1.pt"
        artifact_path = artifacts_dir / "rl_token_encoder.pt"
        shutil.copy2(source_checkpoint, exported_checkpoint)

        model_config = RLTokenConfig(**checkpoint["model_config"])
        training_config = RLTokenStage1Config(**checkpoint["training_config"])
        trainer = RLTokenStage1Trainer(
            RLTokenAutoencoder(model_config),
            representation,
            config=training_config,
            device="cpu",
        )
        loaded_steps = trainer.load_checkpoint(exported_checkpoint)
        if loaded_steps != completed_steps:
            raise RuntimeError("Reloaded Stage 1 step count disagrees")
        trainer.export_encoder(artifact_path)

        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        artifact_fingerprint = artifact.get("artifact_fingerprint")
        if not isinstance(artifact_fingerprint, str) or len(artifact_fingerprint) != 64:
            raise RuntimeError("Exported encoder fingerprint is invalid")

        final_checkpoint = final_root / "training_state/rlt_stage1.pt"
        final_artifact = final_root / "artifacts/rl_token_encoder.pt"
        run_manifest = {
            "format": "cyclo.groot.rlt.stage1_run/v1",
            "status": "completed",
            "job_id": job_id,
            "dataset_roots": dataset_roots,
            "groot_checkpoint": groot_checkpoint,
            "policy_weight_fingerprint": representation["policy_weight_fingerprint"],
            "policy_checkpoint_fingerprint": representation[
                "policy_checkpoint_fingerprint"
            ],
            "policy_processor_fingerprint": representation[
                "policy_processor_fingerprint"
            ],
            "action_normalization_id": representation["action_normalization_id"],
            "action_codec_id": representation["action_codec_id"],
            "completed_steps": completed_steps,
            "batch_size": TRAINING_BATCH_SIZE,
            "artifact": {
                "path": str(final_artifact),
                "artifact_fingerprint": artifact_fingerprint,
            },
            "checkpoint": {"path": str(final_checkpoint)},
        }
        atomic_json_save(
            training_state_dir / "rlt_stage1.pt.run.json",
            run_manifest,
        )

        for directory, child_directories, files in os.walk(temporary_root):
            os.chown(directory, 1000, 1000)
            for name in child_directories:
                os.chown(Path(directory) / name, 1000, 1000)
            for name in files:
                os.chown(Path(directory) / name, 1000, 1000)
        temporary_root.rename(final_root)
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "completed_steps": completed_steps,
                "output_dir": str(final_root),
                "encoder_artifact_path": str(final_root / "artifacts/rl_token_encoder.pt"),
                "checkpoint_path": str(final_root / "training_state/rlt_stage1.pt"),
                "manifest_path": str(
                    final_root / "training_state/rlt_stage1.pt.run.json"
                ),
                "artifact_fingerprint": artifact_fingerprint,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
