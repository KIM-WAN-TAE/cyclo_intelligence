// Copyright 2026 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import React, { useEffect, useRef, useState } from 'react';
import { useSelector } from 'react-redux';
import clsx from 'clsx';
import ROSLIB from 'roslib';
import rosConnectionManager from '../utils/rosConnectionManager';

// Mirrors interfaces/msg/RtcStatus.msg constants.
export const RTC_STATE_LABELS = {
  0: 'Unconfigured',
  1: 'Cold warmup',
  2: 'Running',
  3: 'Paused',
  4: 'Stopped',
  5: 'Fault latched',
  6: 'Infeasible',
};

export const rtcStateLabel = (code) => (
  RTC_STATE_LABELS[Number(code)] ?? `Unknown (${code})`
);

export const rtcStateTone = (code) => {
  switch (Number(code)) {
    case 2:
      return 'bg-green-50 text-green-800 border-green-300';
    case 1:
    case 3:
      return 'bg-blue-50 text-blue-800 border-blue-300';
    case 5:
      return 'bg-red-50 text-red-800 border-red-300';
    case 6:
      return 'bg-amber-50 text-amber-800 border-amber-300';
    default:
      return 'bg-gray-50 text-gray-700 border-gray-300';
  }
};

// The scheduler and the generation math version independently and must never
// be conflated. PiGDM reports autograd; NVIDIA's SFR conditioner does not.
export const methodSummary = (status = {}) => {
  const scheduler = status.scheduler_method || 'unknown';
  const generation = status.generation_method || 'unknown';
  const autograd = status.rtc_autograd ? 'autograd' : 'no-autograd';
  return `${scheduler} + ${generation} (${autograd})`;
};

const Row = ({ label, value, title, tone }) => (
  <div className={clsx('flex', 'justify-between', 'gap-2', 'text-xs', 'py-0.5')}>
    <span className="text-gray-500 shrink-0" title={title}>{label}</span>
    <span
      className={clsx('font-mono', 'truncate', 'text-right', tone || 'text-gray-800')}
    >
      {value}
    </span>
  </div>
);

// Slack is d_pred - d_actual: how many ticks of headroom the last merge had.
// It decays toward zero over many merges before a miss actually happens, so it
// is the leading indicator an operator can act on mid-run. A miss counter only
// reports the event after it has already occurred.
export const slackTone = (slack) => {
  if (!Number.isFinite(slack)) return 'text-gray-800';
  if (slack <= 0) return 'text-red-700 font-semibold';
  if (slack <= 1) return 'text-amber-700 font-semibold';
  return 'text-gray-800';
};

export const gradeTone = (grade) => {
  switch (String(grade || '').toUpperCase()) {
    case 'SOFT':
      return 'text-amber-700';
    case 'DEGRADED':
      return 'text-amber-800 font-semibold';
    case 'FORCED':
      return 'text-red-700 font-semibold';
    default:
      return 'text-gray-800';
  }
};

// A forced merge means the installed chunk could not cover another replan, so a
// late chunk was merged rather than draining into an underrun. That is a
// different failure from a late response and is surfaced separately.
export const forecastSummary = (status = {}) => {
  const misses = Number(status.forecast_misses ?? 0);
  const degrades = Number(status.forecast_degrades ?? 0);
  const forced = Number(status.forecast_forced_merges ?? 0);
  return `${misses} miss / ${degrades} degraded / ${forced} forced`;
};

const RtcStatusPanel = ({ backend = 'groot' }) => {
  const [status, setStatus] = useState(null);
  const rosbridgeUrl = useSelector((state) => state.ros?.rosbridgeUrl);
  const topicRef = useRef(null);

  useEffect(() => {
    let cancelled = false;

    const subscribe = async () => {
      const ros = await rosConnectionManager.getConnection(rosbridgeUrl);
      if (!ros || cancelled) return;
      topicRef.current = new ROSLIB.Topic({
        ros,
        name: `/${backend}/rtc_status`,
        messageType: 'interfaces/msg/RtcStatus',
      });
      topicRef.current.subscribe((msg) => {
        if (!cancelled) setStatus(msg);
      });
    };

    subscribe().catch(() => {
      // Telemetry is observability only; a missing topic must never break the
      // inference page.
    });

    return () => {
      cancelled = true;
      if (topicRef.current) {
        try {
          topicRef.current.unsubscribe();
        } catch (error) {
          // Unsubscribing a dead connection is not actionable here.
        }
        topicRef.current = null;
      }
    };
  }, [backend, rosbridgeUrl]);

  if (!status) return null;

  const inFlight = status.request_in_flight ? 'yes' : 'no';
  const fault = String(status.fault || '');
  const isPigdm = status.generation_method === 'groot_n17_pigdm_v1';

  return (
    <div
      className={clsx(
        'rounded-lg', 'border', 'p-2', 'mb-2.5', rtcStateTone(status.rtc_state)
      )}
      data-testid="rtc-status-panel"
    >
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs font-semibold">
          {isPigdm ? 'GR00T PiGDM RTC (VJP)' : 'GR00T SFR-RTC (no-autograd)'}
        </span>
        <span className="text-xs font-mono">{rtcStateLabel(status.rtc_state)}</span>
      </div>

      <Row
        label="Method"
        value={methodSummary(status)}
        title="Scheduler and generation methods are reported separately."
      />
      <Row label="Timing" value={String(status.timing_phase || '')} />
      <Row
        label={isPigdm ? 'PiGDM β' : 'SFR ramp'}
        value={Number(
          isPigdm ? status.rtc_guidance_weight : status.rtc_ramp_rate
        ).toFixed(2)}
      />
      <Row label="Tick" value={String(status.action_tick ?? 0)} />
      <Row
        label="Queue"
        value={`${status.queue_size ?? 0}/${status.prediction_horizon ?? 0}`}
      />
      <Row
        label="s_min / prefix"
        value={`${status.rtc_min_execution_horizon ?? 0} / ${status.prefix_rows ?? 0}`}
        title="s_min is the minimum execution horizon, not Action Steps."
      />
      <Row
        label="Delay pred/act"
        value={`${status.predicted_delay_ticks ?? 0} / ${status.actual_delay_ticks ?? 0}`}
      />
      <Row
        label="Slack"
        value={`${status.delay_margin_observed ?? 0} ticks`}
        tone={slackTone(Number(status.delay_margin_observed))}
        title={
          'd_pred - d_actual on the last merge. This decays toward zero well '
          + 'before a miss occurs, so watch it rather than the miss counter.'
        }
      />
      <Row
        label="Forecast"
        value={
          `${status.base_delay_ticks ?? 0} + ${status.delay_margin_ticks ?? 0}`
          + ` (${status.delay_margin_mode || 'fixed'}, n=${status.delay_bias_samples ?? 0})`
        }
        title={
          'Compute-only base plus the measured round-trip bias. In adaptive '
          + 'mode the margin is sized from n observed merges.'
        }
      />
      <Row
        label="Inference"
        value={`${Number(status.last_inference_duration_s ?? 0).toFixed(3)} s`}
      />
      <Row label="In flight" value={inFlight} />
      <Row
        label="Boundary Δ"
        value={Number(status.last_boundary_delta ?? 0).toFixed(4)}
      />
      <Row
        label={isPigdm ? 'Guided err' : 'Frozen err'}
        value={Number(status.last_frozen_prefix_error ?? 0).toFixed(6)}
        title={
          isPigdm
            ? 'Deviation across full-weight PiGDM prefix rows.'
            : 'Frozen-prefix round-trip error through the saved processor.'
        }
      />
      <Row
        label="Forecast grade"
        value={String(status.forecast_grade || 'CLEAN')}
        tone={gradeTone(status.forecast_grade)}
        title={
          'CLEAN merged inside the predicted-latency region. SOFT overran '
          + 'slightly and still merged. DEGRADED dropped the response and '
          + 'replanned. FORCED merged late because the queue could not cover '
          + 'a replan.'
        }
      />
      <Row
        label="Misses"
        value={forecastSummary(status)}
        tone={
          Number(status.forecast_forced_merges ?? 0) > 0
            ? 'text-red-700 font-semibold'
            : undefined
        }
      />
      <Row
        label="Publishing"
        value={status.publish_to_robot ? 'ROBOT' : 'preview only'}
      />

      {fault && (
        <div className="mt-1 text-xs break-words" role="alert">
          {fault}
        </div>
      )}
    </div>
  );
};

export default RtcStatusPanel;
