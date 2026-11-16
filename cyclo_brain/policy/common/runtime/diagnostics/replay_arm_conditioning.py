#!/usr/bin/env python3
"""Offline comparison of recorded 100Hz targets; no ROS or robot execution.

The recorded future is available in full in this experiment. Runtime lookahead
is restricted to the committed queue and clamps at its tail. This replay does
not validate model feedback, task success, physical current or motor profiles.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_runtime.arm_command_smoothing import ArmCommandSmoother, ArmSmoothingConfig


def compare(raw, hz=100.):
    if raw.ndim != 2 or raw.shape[1] != 16 or len(raw) < 4*hz or not np.isfinite(raw).all():
        raise ValueError('requires finite SG2 16D action data lasting at least four seconds')
    indices = np.r_[0:7, 8:15]
    trim = int(hz)
    sos = signal.butter(3, 3, fs=hz, btype='highpass', output='sos')
    base_hf = signal.sosfiltfilt(sos, raw[:, indices], axis=0)[trim:-trim]
    base_rms = np.sqrt(np.mean(base_hf**2))
    results = []
    for lookahead in (0., .03, .06, .08, .10):
        config = ArmSmoothingConfig(lookahead_s=lookahead)
        smoother = ArmCommandSmoother(indices, config=config)
        smoother.reset(raw[0])
        outputs, accelerations, velocities, timings = [], [np.zeros(14)], [], []
        for index, action in enumerate(raw):
            future_index = min(index + round(lookahead*hz), len(raw)-1)
            target = action.copy()
            target[indices] = raw[future_index, indices]
            start = time.perf_counter()
            outputs.append(smoother.step(target, 1/hz))
            timings.append(time.perf_counter()-start)
            accelerations.append(smoother.acceleration)
            velocities.append(smoother.velocity)
        output = np.asarray(outputs)
        hf = signal.sosfiltfilt(sos, output[:, indices], axis=0)[trim:-trim]
        error = output[trim:-trim, indices]-raw[trim:-trim, indices]
        lag_grid = range(-round(.2*hz), round(.5*hz)+1)
        # Common interval prevents each shift being scored on different data.
        times = np.arange(trim, len(raw)-trim)
        costs = [np.mean((output[times, :][:, indices]-raw[times-lag, :][:, indices])**2)
                 for lag in lag_grid]
        results.append(dict(config=vars(config),
            additional_best_fit_lag_ms=list(lag_grid)[int(np.argmin(costs))]*1000/hz,
            high_frequency_rms_reduction_pct=float(100*(1-np.sqrt(np.mean(hf**2))/base_rms)) if base_rms else None,
            difference_from_raw_rms_deg=float(np.rad2deg(np.sqrt(np.mean(error**2)))),
            difference_from_raw_p95_deg=float(np.rad2deg(np.percentile(np.abs(error),95))),
            difference_from_raw_max_deg=float(np.rad2deg(np.max(np.abs(error)))),
            max_velocity_rad_s=float(np.max(np.abs(velocities))),
            max_acceleration_rad_s2=float(np.max(np.abs(accelerations))),
            max_jerk_rad_s3=float(np.max(np.abs(np.diff(accelerations,axis=0)*hz))),
            grippers_unchanged=bool(np.array_equal(output[:,[7,15]],raw[:,[7,15]])),
            compute_p99_ms=float(np.percentile(timings,99)*1000)))
    return dict(samples=len(raw), hz=hz, candidates=results,
        physical_validation=False, automatically_enable=False,
        limitations=[__doc__, 'High-frequency energy may include intentional movement.',
                     'Max error and task success must be reviewed, not only average lag or smoothness.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as saved:
        result = compare(saved['raw'])
    result['source'] = str(args.input.resolve())
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(args.output)


if __name__ == '__main__':
    main()
