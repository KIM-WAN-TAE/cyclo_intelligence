"""Run the original insertion anchor + learned residual + feedback offline.

Usage in the GR00T container:
  python -m runtime.rlt_insertion_offline --bundle /workspace/checkpoint/... \
    --model /workspace/model/groot/... --output /workspace/reports/... --realtime

Features/reference contexts are recorded replay, while joints and executed
command acknowledgements come from a virtual servo. No robot client, renderer,
contact dynamics, or transport is constructed. This is a component simulation,
not an evaluation of physical insertion success or live image features.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import time
from types import SimpleNamespace
import traceback

import numpy as np
import torch

from .rlt_adapter import GR00TRLTInferenceAdapter
from .rlt_insertion import InsertionRLTInferenceAdapter


def _longest_segment(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['run']].append(i)
    segments = []
    for indices in groups.values():
        current = []
        for i in sorted(indices, key=lambda i: (rows[i]['start'], rows[i]['end'])):
            if current and (rows[current[-1]]['end'] != rows[i]['start'] or rows[current[-1]]['end'] - rows[current[-1]]['start'] != 10):
                segments.append(current)
                current = []
            current.append(i)
        if current:
            segments.append(current)
    return max(segments, key=lambda ids: sum(rows[i]['end'] - rows[i]['start'] for i in ids))


def simulate(adapter, replay, frames, *, realtime=False, bias=0., noise=0., seed=0):
    if not isinstance(adapter, InsertionRLTInferenceAdapter):
        raise ValueError('This offline runner requires the insertion residual codec')
    if frames < 1 or frames > 100000 or not np.isfinite(bias) or abs(bias) > .004 or not np.isfinite(noise) or noise < 0:
        raise ValueError('Invalid frame count, acknowledged bias, or sensor noise')
    if replay['spec'] != asdict(adapter.spec):
        raise ValueError('Replay and loaded insertion policy contracts disagree')
    t = replay['tensors']; rows = replay['metadata']['row_provenance']
    ids = _longest_segment(rows)
    schedule = np.concatenate([np.full(rows[i]['end'] - rows[i]['start'], i, dtype=np.int64) for i in ids])
    first = int(schedule[0])
    initial = t['proprio'][first].numpy() * adapter.state_scale + adapter.state_center
    # Pay module import/URDF preparation before entering the control clock.
    adapter.anchor.prepare_coordinates()
    q = initial.copy(); previous = initial[8:15].copy()
    adapter.reset_execution(q)
    rng = np.random.default_rng(seed)
    elapsed = []; rows_out = []; misses = 0; resets = 0; max_left = max_step = max_correction = max_residual = 0.
    started = time.monotonic()
    for tick in range(frames):
        if realtime:
            pause = started + tick / 15 - time.monotonic()
            if pause > 0:
                time.sleep(pause)
        frame = tick % len(schedule)
        if frame == 0 and tick:
            q = initial.copy(); previous = initial[8:15].copy()
            adapter.reset_execution(q); resets += 1
        i = int(schedule[frame])
        sensed = q.copy()
        sensed[8:15] += rng.normal(0, noise, 7).astype(np.float32)
        start = time.perf_counter()
        if frame % 10 == 0:
            residual = adapter.update_residual_from_features(t['z_rl'][i:i+1], sensed, t['reference_actions'][i:i+1])
            max_residual = max(max_residual, float(np.max(np.abs(residual))))
        command = adapter.get_action_step(sensed, previous, frame=frame)
        work = time.perf_counter() - start
        elapsed.append(work); misses += int(work > 1/15)
        assert command.shape == (16,) and command.dtype == np.float32 and np.isfinite(command).all()
        np.testing.assert_array_equal(command[:8], initial[:8])
        assert command[15] == initial[15]
        max_left = max(max_left, float(np.max(np.abs(command[:7] - initial[:7]))))
        max_step = max(max_step, float(np.max(np.abs(command[8:15] - previous))))
        diagnostic = adapter.step_controller.feedback.last_diagnostic
        max_correction = max(max_correction, diagnostic['maximum_command_adjustment_rad'])
        # Acknowledgement contains the command actually applied by this virtual
        # actuator, including its disturbance; it is not an echo of the sent one.
        executed = command.astype(np.float64)
        executed[8:15] += bias
        delta = (1-np.exp(-(1/15)/.08)) * (executed-q)
        q = (q+np.clip(delta, -1.5/15, 1.5/15)).astype(np.float32)
        previous = executed[8:15].copy()
        assert np.isfinite(q).all()
        rows_out.append(np.r_[tick/15, frame, i, q, command, previous, diagnostic['maximum_command_adjustment_rad'], work])
        if tick % 150 == 0:
            print(json.dumps({'phase': 'original_anchor_residual_feedback', 'bias_rad': bias, 'ticks': tick, 'target': frames, 'deadline_misses': misses}), flush=True)
    result = {'passed': max_left == 0 and misses == 0, 'control_frames': frames, 'control_hz': 15, 'simulated_seconds': frames/15, 'wall_seconds': time.monotonic()-started, 'realtime_paced': realtime, 'explicit_simulation_resets': resets, 'recorded_run': rows[first]['run'], 'cached_feature_contexts_in_segment': len(ids), 'seed': seed, 'acknowledged_actuator_bias_rad': bias, 'sensor_noise_std_rad': noise, 'original_anchor_used': True, 'original_coordinate_decoder_used': True, 'original_command_feedback_used': True, 'left_arm_command_delta_max_rad': max_left, 'right_command_increment_max_rad': max_step, 'residual_abs_max_rad': max_residual, 'feedback_adjustment_max_rad': max_correction, 'step_work_max_ms': max(elapsed)*1000, 'step_work_p99_ms': float(np.percentile(elapsed,99)*1000), 'step_work_deadline_misses': misses}
    return result, np.array(rows_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=450)
    parser.add_argument('--realtime', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Small per-frame CPU MLPs: avoid an OpenMP team competing with the IK
    # solver. Configure this runner only, not the shared GR00T service.
    torch.set_num_threads(1)
    report = {'scope': 'Offline original-anchor + learned-residual + executed-command-feedback servo simulation with recorded features', 'physical_commands_sent': 0, 'original_checkpoint_modified': False, 'excluded': ['live GR00T feature extraction', 'contact and object dynamics', 'task success evaluation', 'existing UI/chunk-service per-frame integration']}
    try:
        policy = SimpleNamespace(model=SimpleNamespace(device='cpu'), get_tt_rtc_model_contract=lambda: {'action_horizon': 32, 'action_dimension': 16})
        adapter = GR00TRLTInferenceAdapter.load(policy, args.bundle, args.model)
        report['adapter_type'] = type(adapter).__name__
        report['execution_status'] = adapter.execution_status()
        report['policy_identity'] = adapter.recording_identity
        report['source_model_checkpoint_fingerprint'] = adapter._groot_checkpoint_fingerprint
        replay = torch.load(args.bundle/'replay_cache/replay.pt', map_location='cpu', weights_only=True)
        report['scenarios'] = []
        for label, bias, noise, seed in [('nominal', 0., 0., 20261026), ('acknowledged_bias_and_noise', .002, .0005, 20261027)]:
            result, trace = simulate(adapter, replay, args.frames, realtime=args.realtime, bias=bias, noise=noise, seed=seed)
            report['scenarios'].append({'label': label, **result})
            np.savez_compressed(args.output/(label+'_trace.npz'), trace=trace)
            print(json.dumps(result), flush=True)
        report['passed'] = all(s['passed'] for s in report['scenarios'])
    except Exception as error:
        report['passed'] = False
        report['error'] = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
        raise
    finally:
        (args.output/'original_controller_simulation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    if not report['passed']:
        raise SystemExit('Offline control checks failed; see report')


if __name__ == '__main__':
    main()
