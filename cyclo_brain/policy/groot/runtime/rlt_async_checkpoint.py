"""Publish immutable Async RLT snapshots without blocking inference."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
from uuid import uuid4

from cyclo_brain.algorithm.rl.rlt import build_stage2_training_round


class RLTAsyncCheckpoint:
    def __init__(self, adapter):
        self.adapter = adapter
        self._lock = threading.Lock()
        self._thread = None
        self._closed = False
        self._error = None
        self._saved = None

    def request(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("RLT checkpoint publisher is closed")
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("RLT checkpoint save is already running")
            if self.adapter._async_training is None or self.adapter._async_run is None:
                raise RuntimeError("Async RL has no learner state to save")
            self._error = None
            self._thread = threading.Thread(
                target=self._save,
                name="rlt-bundle-save",
                daemon=True,
            )
            self._thread.start()

    request_save = request

    def status(self):
        with self._lock:
            saving = bool(self._thread and self._thread.is_alive())
            saved = dict(self._saved or {})
            return {
                "saving": saving,
                "save_error": self._error,
                "saved_bundle_path": saved.get("path", ""),
                "saved_critic_updates": saved.get("critic_updates", 0),
                "saved_actor_updates": saved.get("actor_updates", 0),
            }

    def close(self):
        with self._lock:
            self._closed = True
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _save(self):
        try:
            adapter = self.adapter
            snapshot = adapter._async_training.checkpoint_snapshot()
            run = adapter._async_run
            replay = snapshot["replay"]
            count = int(snapshot["learner"]["completed_critic_updates"])
            actor_count = int(snapshot["learner"]["completed_actor_updates"])
            parent = Path(adapter.bundle.root).resolve().parent
            output = parent / f"async_rlt_c{count}_{uuid4().hex[:12]}"
            with tempfile.TemporaryDirectory(prefix=".rlt-save-", dir=parent) as temporary:
                staging = Path(temporary) / "bundle"
                replay_root = staging / "replay_cache"
                replay.save(replay_root)
                reference = replay.metadata["reference_extraction"]
                training_round = build_stage2_training_round(
                    replay_root,
                    expected_spec_fingerprint=replay.spec_fingerprint,
                    reference_seed=reference.get("seed"),
                    feature_batch_size=reference["feature_batch_size"],
                    sampling_seed=snapshot["history"][-1]["sampling_seed"],
                    batch_size=adapter._async_replay.batch_size,
                    steps=max(1, count - snapshot["history"][-1]["starting_critic_updates"]),
                    starting_critic_updates=snapshot["history"][-1]["starting_critic_updates"],
                )
                run.bind_training_round(training_round, replay_root=replay_root)
                history = list(snapshot["history"])
                history[-1]["ending_critic_updates"] = count
                run.async_state = {
                    "format": "cyclo.rlt.async_training/v1",
                    "sampling_generator": snapshot["sampling_generator"],
                    "history": history,
                }
                run.save(
                    staging,
                    learner_state=snapshot["learner"],
                    verification_slot=lambda: adapter.inference_slot(background=True),
                )
                os.replace(staging, output)
            with self._lock:
                self._saved = {
                    "path": str(output),
                    "critic_updates": count,
                    "actor_updates": actor_count,
                }
        except Exception as error:
            with self._lock:
                self._error = f"{type(error).__name__}: {error}"
