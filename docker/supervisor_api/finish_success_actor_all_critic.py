import json
import sys
import time
import urllib.error
import urllib.request


BASE_URL = "http://127.0.0.1:7100"
DATASET = "/workspace/lerobot/Task_Inference_0922_MCAP_full_with_trimmed_success_lerobot_v21"
GROOT_CHECKPOINT = "/workspace/model/groot/Dongkkka/drill_60k_new"
ENCODER = "/workspace/checkpoint/rlt/stage1/steps_005000_a50c80429b01/artifacts/rl_token_encoder.pt"
STEPS = 5_000
BATCH_SIZE = 16
SAVE_FREQ = 5_000


def request_json(method, path, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE_URL + path,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} failed ({exc.code}): {detail}") from exc


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def wait_for_replay():
    last_report = 0.0
    while True:
        status = request_json("GET", "/rlt-stage2/replay/status")
        state = status.get("status")
        now = time.monotonic()
        if now - last_report >= 60 or state != "running":
            emit(
                "replay_status",
                status=state,
                phase=status.get("phase"),
                completed_features=status.get("completed_features"),
                total_features=status.get("total_features"),
                percentage=status.get("percentage"),
                eta_seconds=status.get("eta_seconds"),
            )
            last_report = now
        if state == "completed":
            if int(status.get("transition_count") or 0) <= 0:
                raise RuntimeError("Replay completed without transitions")
            return status
        if state in {"failed", "stopped"}:
            raise RuntimeError(f"Replay {state}: {status.get('message')}")
        time.sleep(10)


def validate_data(payload, label):
    started = request_json("POST", "/rlt-stage2/validate-data", payload)
    validation_id = started["validation_id"]
    emit("validation_started", label=label, validation_id=validation_id)
    while True:
        report = request_json("GET", f"/rlt-stage2/validate-data/{validation_id}")
        state = report.get("status")
        if state == "ready":
            emit(
                "validation_ready",
                label=label,
                validation_id=validation_id,
                transition_count=report.get("transition_count"),
                replay_path=report.get("replay_path"),
            )
            return validation_id, report
        if state == "blocked":
            raise RuntimeError(f"{label} validation blocked: {report.get('message')}")
        time.sleep(5)


def train(payload, label):
    started = request_json("POST", "/rlt-stage2/start", payload)
    expected_job_id = started.get("job_id")
    emit(
        "training_started",
        label=label,
        job_id=expected_job_id,
        output_dir=started.get("output_dir"),
    )
    last_report = 0.0
    while True:
        status = request_json("GET", "/rlt-stage2/status")
        if status.get("job_id") != expected_job_id:
            raise RuntimeError(
                f"{label} job changed unexpectedly: {status.get('job_id')} != {expected_job_id}"
            )
        state = status.get("status")
        now = time.monotonic()
        if now - last_report >= 60 or state != "running":
            emit(
                "training_status",
                label=label,
                status=state,
                phase=status.get("phase"),
                completed_steps=status.get("completed_steps"),
                total_steps=status.get("total_steps"),
                percentage=status.get("percentage"),
                eta_seconds=status.get("eta_seconds"),
                actor_loss=status.get("actor_loss"),
                critic_loss=status.get("critic_loss"),
            )
            last_report = now
        if state == "completed":
            emit("training_completed", label=label, output_dir=status.get("output_dir"))
            return status
        if state in {"failed", "stopped"}:
            raise RuntimeError(f"{label} {state}: {status.get('message')}")
        time.sleep(10)


def actor_request():
    return {
        "training_phase": "actor_warmup",
        "actor_warmup_data_scope": "success_only",
        "replay_bundle_path": "",
        "data_validation_id": "",
        "initialization_mode": "new",
        "dataset_paths": [DATASET],
        "groot_checkpoint": GROOT_CHECKPOINT,
        "expected_groot_checkpoint": "",
        "rl_token_encoder_path": ENCODER,
        "rlt_bundle_path": "",
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "save_freq": SAVE_FREQ,
    }


def critic_request(actor_bundle):
    return {
        "training_phase": "critic_warmup",
        "actor_warmup_data_scope": "all",
        "replay_bundle_path": "",
        "data_validation_id": "",
        "initialization_mode": "resume",
        "dataset_paths": [DATASET],
        "groot_checkpoint": "",
        "expected_groot_checkpoint": GROOT_CHECKPOINT,
        "rl_token_encoder_path": "",
        "rlt_bundle_path": actor_bundle,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "save_freq": SAVE_FREQ,
    }


def main():
    replay = wait_for_replay()
    emit(
        "replay_completed",
        transition_count=replay.get("transition_count"),
        replay_paths=replay.get("replay_paths"),
    )

    actor = actor_request()
    validation_id, _ = validate_data(actor, "actor_success_only")
    actor["data_validation_id"] = validation_id
    actor_status = train(actor, "actor_success_only")
    actor_bundle = actor_status.get("output_dir")
    phase_state = actor_status.get("phase_state") or {}
    actor_data = phase_state.get("actor_warmup_data") or {}
    if actor_data.get("scope") != "success_only":
        raise RuntimeError(f"Actor scope verification failed: {actor_data}")
    if "actor_warmup" not in phase_state.get("completed_phases", []):
        raise RuntimeError(f"Actor phase verification failed: {phase_state}")
    if int(phase_state.get("critic_warmup_updates") or 0) != 0:
        raise RuntimeError(f"Actor bundle unexpectedly contains Critic updates: {phase_state}")
    emit("actor_verified", actor_bundle=actor_bundle, actor_warmup_data=actor_data)

    critic = critic_request(actor_bundle)
    validation_id, _ = validate_data(critic, "critic_all")
    critic["data_validation_id"] = validation_id
    critic_status = train(critic, "critic_all")
    final_state = critic_status.get("phase_state") or {}
    final_actor_data = final_state.get("actor_warmup_data") or {}
    completed = final_state.get("completed_phases", [])
    if final_actor_data.get("scope") != "success_only":
        raise RuntimeError(f"Final bundle lost success-only Actor lineage: {final_actor_data}")
    if not {"actor_warmup", "critic_warmup"}.issubset(set(completed)):
        raise RuntimeError(f"Final phase verification failed: {final_state}")
    if int(final_state.get("critic_warmup_updates") or 0) != STEPS:
        raise RuntimeError(f"Final Critic update count verification failed: {final_state}")
    emit(
        "pipeline_completed",
        actor_bundle=actor_bundle,
        final_bundle=critic_status.get("output_dir"),
        actor_warmup_data=final_actor_data,
        critic_scope="all",
        completed_phases=completed,
        shadow_structural_pass=critic_status.get("shadow_structural_pass"),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("pipeline_failed", error=str(exc))
        sys.exit(1)
