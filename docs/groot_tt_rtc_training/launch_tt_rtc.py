"""Load the explicit TT-RTC YAML without the limited FinetuneConfig CLI."""

import argparse
import json
from pathlib import Path

import yaml

from gr00t.configs.base_config import Config
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.types import ModalityConfig


def load_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    config = Config()
    config.load_dict(raw)
    config.data.modality_configs = {
        tag: {key: ModalityConfig(**value) for key, value in modalities.items()}
        for tag, modalities in raw["data"]["modality_configs"].items()
    }
    m = config.model
    assert m.training_time_rtc and m.training_time_rtc_enabled
    assert not m.tune_visual and not m.tune_llm and m.tune_top_llm_layers == 0
    assert not m.reproject_vision
    assert m.tune_projector and m.tune_diffusion_model and m.tune_vlln
    assert (m.action_horizon, m.max_action_dim) == (40, 132)
    assert (m.tt_rtc_logical_action_horizon, m.tt_rtc_logical_action_dim) == (32, 16)
    assert m.training_time_rtc_max_delay_steps == m.tt_rtc_max_delay_steps == 6
    assert m.tt_rtc_min_delay_steps == 0 and m.tt_rtc_min_postfix_steps == 26
    assert m.num_timestep_buckets == 1000 and m.num_inference_timesteps == 4
    assert m.training_time_rtc_action_hz == 15.0
    assert m.state_history_length == 1
    config.validate()
    # DatasetFactory.generate_rel_stats reads the module registry, not Config.
    # Register the same parsed objects before it initializes the dataset.
    MODALITY_CONFIGS.update(config.data.modality_configs)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check_only:
        print(json.dumps({"valid": True, "base": config.training.start_from_checkpoint,
                          "output": config.training.output_dir}))
    else:
        from gr00t.experiment.experiment import run

        run(config)
