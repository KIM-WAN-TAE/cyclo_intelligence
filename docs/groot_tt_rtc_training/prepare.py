"""Prepare a dataset view, training YAML, or a trained model's capability sidecar."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import yaml


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def modality():
    return {
        "video": {"delta_indices": [0], "modality_keys": [
            "cam_left_head", "cam_left_wrist", "cam_right_wrist"]},
        "state": {"delta_indices": [0], "modality_keys": ["arm_left", "arm_right"]},
        "action": {"delta_indices": list(range(32)),
                   "modality_keys": ["arm_left", "arm_right"],
                   "action_configs": [{"rep": "ABSOLUTE", "type": "NON_EEF",
                                       "format": "DEFAULT", "state_key": None}] * 2},
        "language": {"delta_indices": [0],
                     "modality_keys": ["annotation.human.task_description"]},
    }


def dataset(args):
    src, dst = Path(args.source).resolve(), Path(args.output).absolute()
    info = read(src / "meta/info.json")
    assert info["fps"] == 15 and info["codebase_version"] == "v2.1"
    expected = [f"arm_{side}_joint{i}" for side in ("l", "r") for i in range(1, 8)]
    expected = expected[:7] + ["gripper_l_joint1"] + expected[7:] + ["gripper_r_joint1"]
    for feature in ("observation.state", "action"):
        assert info["features"][feature]["names"][:16] == expected, feature
    assert info["features"]["action"]["shape"] == [16]
    video = {"cam_left_head": "observation.images.rgb.cam_head",
             "cam_left_wrist": "observation.images.rgb.cam_left_wrist",
             "cam_right_wrist": "observation.images.rgb.cam_right_wrist"}
    assert all(key in info["features"] for key in video.values())
    if dst.exists():
        raise FileExistsError(f"Use a new dataset-view directory: {dst}")
    dst.mkdir(parents=True)
    shutil.copytree(src / "meta", dst / "meta")
    for name in ("data", "videos"):
        (dst / name).symlink_to(src / name, target_is_directory=True)
    layout = {
        kind: {name: {"start": start, "end": start + 8,
                      "original_key": "observation.state" if kind == "state" else "action"}
               for name, start in (("arm_left", 0), ("arm_right", 8))}
        for kind in ("state", "action")
    }
    layout["video"] = {name: {"original_key": key} for name, key in video.items()}
    layout["annotation"] = {"human.task_description": {"original_key": "task_index"}}
    write(dst / "meta/modality.json", layout)
    write(dst / "meta/tt_rtc_source.json", {"source": str(src),
          "info_sha256": sha(src / "meta/info.json"),
          "data_video_policy": "symlink; no re-encoding or numeric rewrite",
          "episode_end_policy": "only complete 32-step windows; no added hold targets"})
    print(dst)


def config(args):
    base = Path(args.base)
    c = read(base / "config.json")
    p = read(base / "processor_config.json")["processor_kwargs"]
    assert c["model_type"] == "Gr00tN1d7"
    assert (c["action_horizon"], c["max_action_dim"], c["max_state_dim"]) == (40, 132, 132)
    assert c["model_name"] == "nvidia/Cosmos-Reason2-2B"
    # Start from the ACTUAL base architecture; never copy Screw_100k layer counts.
    from dataclasses import fields
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config

    keys = {f.name for f in fields(Gr00tN1d7Config)}
    model = {key: value for key, value in c.items() if key in keys}
    model["backbone_model_type"] = "qwen"
    # Carry base preprocessing into the training processor.
    for key in ("image_crop_size", "image_target_size", "shortest_image_edge",
                "crop_fraction", "color_jitter_params", "random_rotation_angle",
                "formalize_language", "apply_sincos_state_encoding"):
        if key in p:
            model[key] = p[key]
    # Saved processors can carry legacy defaults alongside the modern API.
    if model.get("shortest_image_edge") is not None:
        model["image_crop_size"] = None
        model["image_target_size"] = None
    else:
        model["shortest_image_edge"] = None
        model["crop_fraction"] = None
    model.update(training_time_rtc=True, training_time_rtc_enabled=True,
                 training_time_rtc_max_delay_steps=6, training_time_rtc_action_hz=15.0,
                 tt_rtc_min_delay_steps=0, tt_rtc_max_delay_steps=6,
                 tt_rtc_logical_action_horizon=32, tt_rtc_logical_action_dim=16,
                 tt_rtc_model_action_horizon=40, tt_rtc_model_action_dim=132,
                 tt_rtc_min_postfix_steps=26, num_inference_timesteps=4,
                 num_timestep_buckets=1000, tune_visual=False, tune_llm=False,
                 tune_top_llm_layers=0, reproject_vision=False, tune_projector=True,
                 tune_diffusion_model=True, tune_vlln=True, state_history_length=1,
                 use_percentiles=False, use_mean_std=False, use_relative_action=True,
                 state_dropout_prob=0.2, exclude_state=False)
    cfg = {"model": model,
           "data": {"datasets": [{"dataset_paths": [args.dataset],
                                  "embodiment_tag": "new_embodiment", "mix_ratio": 1.0}],
                    "modality_configs": {"new_embodiment": modality()},
                    "override_pretraining_statistics": True, "allow_padding": False,
                    "video_backend": "torchcodec", "seed": 42},
           "training": {"start_from_checkpoint": str(base), "output_dir": args.output,
                        "experiment_name": None, "max_steps": args.steps,
                        "global_batch_size": args.micro_batch, "num_gpus": 1,
                        "gradient_accumulation_steps": args.accumulation,
                        "learning_rate": 1e-4, "weight_decay": 1e-5,
                        "warmup_ratio": 0.05, "optim": "adamw_torch",
                        "bf16": True, "fp16": False, "tf32": True,
                        "save_steps": min(20000, args.steps), "save_total_limit": 3,
                        "save_only_model": False, "logging_steps": 10,
                        "use_wandb": False, "remove_unused_columns": False,
                        "dataloader_num_workers": 2}}
    Path(args.config).parent.mkdir(parents=True, exist_ok=True)
    Path(args.config).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(args.config)


def finalize(args):
    root = Path(args.model)
    c = read(root / "config.json")
    p = read(root / "processor_config.json")["processor_kwargs"]
    state = read(root / "trainer_state.json")
    assert state["global_step"] == args.completed_steps > 0
    assert c.get("training_time_rtc") is True and c.get("training_time_rtc_enabled") is True
    assert not c["tune_visual"] and not c["tune_llm"]
    assert c.get("tune_top_llm_layers", 0) == 0
    assert (c["action_horizon"], c["max_action_dim"]) == (40, 132)
    assert c["tt_rtc_logical_action_horizon"] == 32 and c["tt_rtc_logical_action_dim"] == 16
    assert c["tt_rtc_max_delay_steps"] == c["training_time_rtc_max_delay_steps"] == 6
    assert c["num_inference_timesteps"] == 4 and c["num_timestep_buckets"] == 1000
    assert p["max_action_horizon"] == 40 and p["max_action_dim"] == 132
    assert p["modality_configs"]["new_embodiment"]["action"]["delta_indices"] == list(range(32))
    assert p["modality_configs"]["new_embodiment"]["action"]["modality_keys"] == ["arm_left", "arm_right"]
    for name in ("statistics.json", "embodiment_id.json"):
        assert (root / name).is_file(), name
    weights = sorted(root.glob("*.safetensors"))
    assert weights, "Package full saved weights, not only metadata"
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        for name in set(read(index_path)["weight_map"].values()):
            assert (root / name).is_file(), name
    if (root / "tt_rtc_manifest.json").exists():
        raise FileExistsError("Existing manifest will not be overwritten")
    rtc = {"trained": True, "action_horizon": 32, "action_dimension": 16,
           "model_action_horizon": 40, "model_action_dimension": 132,
           "processor_action_horizon": 40, "processor_action_dimension": 132,
           "num_inference_timesteps": 4, "num_timestep_buckets": 1000,
           "action_hz": 15.0, "min_delay_steps": 0, "max_delay_steps": 6,
           "min_postfix_steps": 26,
           "delay_sampling": {"type": "uniform_integer", "min_inclusive": 0, "max_inclusive": 6},
           "prefix_input": "ground_truth_clean_action", "loss_region": "postfix_only",
           "per_action_timestep": True, "state_timestep": "sampled_flow_time",
           "flow_convention": {"noise_endpoint": 0.0, "clean_endpoint": 1.0,
                               "velocity_target": "action_minus_noise",
                               "time_quantizer": "floor(t*num_timestep_buckets)",
                               "clean_endpoint_code": 1000}}
    evidence = {"completed_steps": args.completed_steps,
                "training_code_revision": args.code_revision,
                "files_sha256": {f.name: sha(f) for f in weights + [
                    root / n for n in ("config.json", "processor_config.json",
                                       "statistics.json", "embodiment_id.json")]},
                "note": "Completion/shape metadata; evaluate separately with saved observations."}
    write(root / "tt_rtc_manifest.json", {"schema": "cyclo.training-time-rtc/v1",
          "training_time_rtc": rtc, "training_evidence": evidence,
          "qualification": {"status": "unqualified", "deployment": "simulation_only"}})
    print(root / "tt_rtc_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--source", required=True)
    d.add_argument("--output", required=True)
    c = sub.add_parser("config")
    for key in ("base", "dataset", "output", "config"):
        c.add_argument("--" + key, required=True)
    c.add_argument("--steps", type=int, default=100000)
    c.add_argument("--micro-batch", type=int, default=4)
    c.add_argument("--accumulation", type=int, default=4)
    f = sub.add_parser("finalize")
    f.add_argument("--model", required=True)
    f.add_argument("--completed-steps", type=int, required=True)
    f.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    {"dataset": dataset, "config": config, "finalize": finalize}[args.command](args)
