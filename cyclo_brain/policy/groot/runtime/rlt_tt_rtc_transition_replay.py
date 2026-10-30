"""Observed discounted episode-return targets for every TT-RTC decision.

Observation t conditions on six queued commands and predicts actions t+6:t+16.
Each complete recorded window learns S * gamma**(N-t-1), with no next-Q
bootstrap. Zero bootstrap means direct return supervision, not episode done.
Actor features and legacy TD replay can be converted without VLA inference.
"""
from collections import defaultdict
import math
import torch

from cyclo_brain.contracts.rlt import (
    TT_RTC_RETURN_CACHE_SUBDIR,
    TT_RTC_RETURN_REWARD_CONTRACT,
)
from .rlt_stage2_dataset import RLTStage2FeatureReplay
from .rlt_tt_rtc_actor_replay import ROLE as ACTOR_ROLE, PREFIX

ROLE = "tt_rtc_transition/v1"
CACHE_SUBDIR = TT_RTC_RETURN_CACHE_SUBDIR
REWARD_CONTRACT = TT_RTC_RETURN_REWARD_CONTRACT


def discounted_terminal_return_targets(replay, *, discount=None):
    """Validate recorded windows and compute one return per observation."""
    if replay.metadata.get("replay_role") not in {ACTOR_ROLE, ROLE}:
        raise ValueError("TT-RTC returns require saved prefix-conditioned inputs")
    if discount is None:
        discount = replay.metadata.get("config", {}).get("discount", 0.99)
    if (isinstance(discount, bool) or not isinstance(discount, (int, float))
            or not math.isfinite(discount) or not 0 < discount <= 1):
        raise ValueError("TT-RTC discount must be in (0, 1]")
    if replay.metadata.get("terminal_hold_policy"):
        raise ValueError("Terminal-hold Actor replay contains synthetic targets; real windows are required")
    if replay.spec.chunk_length != 10 or replay.metadata.get("prefix_length") != PREFIX:
        raise ValueError("TT-RTC returns require ten actions and six queued commands")
    rows = replay.metadata.get("row_provenance", [])
    if not rows or len(rows) != len(replay):
        raise ValueError("TT-RTC observation/action provenance is incomplete")
    episodes = defaultdict(dict)
    for i, row in enumerate(rows):
        t = row.get("observation_frame_index")
        if (type(t) is not int or t < 0 or row.get("action_start_frame_index") != t + PREFIX
                or row.get("action_stop_frame_index") != t + PREFIX + 10
                or type(row.get("episode_success")) is not bool):
            raise ValueError("TT-RTC observation/action offsets or outcomes disagree")
        if (row.get("synthetic_hold") or any(row.get("prefix_padding_mask", []))
                or any(row.get("target_padding_mask", []))):
            raise ValueError("TT-RTC returns require real recorded windows, without synthetic padding")
        key = (row["dataset_root"], row["episode_index"])
        if t in episodes[key]:
            raise ValueError("Duplicate TT-RTC observation frame")
        episodes[key][t] = i
    lengths = {}
    for key, indices in episodes.items():
        if sorted(indices) != list(range(max(indices) + 1)):
            raise ValueError("TT-RTC stride-one replay has missing observation frames")
        length = max(indices) + PREFIX + 10
        if len({rows[i]["episode_success"] for i in indices.values()}) != 1:
            raise ValueError("TT-RTC episode outcomes disagree")
        for i in indices.values():
            recorded_length = rows[i].get("episode_length", length)
            if type(recorded_length) is not int or recorded_length != length:
                raise ValueError("TT-RTC episode length disagrees with complete recorded windows")
        lengths[key] = length
    values = [float(row["episode_success"]) * discount ** (
        lengths[(row["dataset_root"], row["episode_index"])] - row["observation_frame_index"] - 1
    ) for row in rows]
    return values, lengths, float(discount)


def as_discounted_terminal_return_replay(replay, *, discount=None):
    """Return an independent MC replay, preserving its state/action codec."""
    values, lengths, discount = discounted_terminal_return_targets(replay, discount=discount)
    tensors = {k: v.clone() for k, v in replay.tensors.items()}
    anchor = tensors["z_rl"]
    tensors.update(
        reward=anchor.new_tensor(values).reshape(-1, 1),
        bootstrap_discount=anchor.new_zeros(len(values), 1),
        next_z_rl=torch.zeros_like(tensors["z_rl"]),
        next_proprio=torch.zeros_like(tensors["proprio"]),
        next_reference_actions=torch.zeros_like(tensors["reference_actions"]),
        next_committed_prefix=torch.zeros_like(tensors["committed_prefix"]),
    )
    starts = {(row["dataset_root"], row["episode_index"], row["observation_frame_index"])
              for row in replay.metadata["row_provenance"]}
    provenance = []
    for row in replay.metadata["row_provenance"]:
        key = (row["dataset_root"], row["episode_index"])
        t = row["observation_frame_index"]
        next_t = t + 10
        provenance.append({**row, "episode_length": lengths[key],
            "next_request_after_action_steps": 4, "next_request_frame_index": next_t,
            "next_observation_frame_index": next_t if (*key, next_t) in starts else None,
            "target_end_frame_index": lengths[key], "elapsed_steps": lengths[key] - t,
            "target_kind": "observed_terminal_return", "terminal_return": True,
        })
    metadata = {**replay.metadata, "replay_role": ROLE,
        "supported_training_phases": ["actor_warmup", "critic_warmup", "rl"],
        "config": {**replay.metadata.get("config", {}), "discount": discount,
                   "decision_interval_steps": 10, "return_target": "observed_episode_return"},
        "timing_contract": "reconstructed_fixed_prefix_6_output_10/v1",
        "reward_contract": REWARD_CONTRACT, "target_estimator": "monte_carlo",
        "bootstrap_policy": "disabled_for_observed_returns",
        "terminal_return_count": len(values), "transition_count": len(values),
        "row_provenance": provenance,
    }
    metadata.pop("data_validation", None)
    return RLTStage2FeatureReplay(replay.spec, tensors, metadata=metadata)


def build_tt_rtc_transition_replay(actor_replay, *, output_root, discount=0.99):
    """Build the default TT-RTC Critic/RL replay with all-interval returns."""
    replay = as_discounted_terminal_return_replay(actor_replay, discount=discount)
    replay.save(output_root)
    return RLTStage2FeatureReplay.load(output_root, expected_spec=replay.spec)


def main():
    """Migrate a saved replay into a new directory, without model inference."""
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-replay', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--discount', type=float, default=None)
    args = parser.parse_args()
    source = Path(args.input_replay).expanduser().absolute()
    output = Path(args.output_dir).expanduser().absolute()
    if output.is_symlink() or output.resolve() == source.resolve() or (
            output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError('Return replay output must be a new or empty directory separate from the source')
    replay = RLTStage2FeatureReplay.load(source)
    converted = as_discounted_terminal_return_replay(replay, discount=args.discount)
    converted.save(output)
    print(json.dumps({'replay_path': str(output), 'transition_count': len(converted),
        'reward_contract': REWARD_CONTRACT, 'target_estimator': 'monte_carlo',
        'positive_return_count': int((converted.tensors['reward'] > 0).sum()),
        'average_return': converted.average_reward}, ensure_ascii=False))


if __name__ == '__main__':
    main()
