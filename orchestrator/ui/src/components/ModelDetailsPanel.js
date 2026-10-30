// Copyright 2025 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0

import React, { useEffect, useState } from 'react';
import clsx from 'clsx';
import { MdInfoOutline } from 'react-icons/md';

const API_BASE = '/api';

const displayValue = (value, fallback = '—') => (
  value === null || value === undefined || value === '' ? fallback : value
);

export const runtimeStepsLabel = (details, actionSteps) => {
  const selected = Math.max(0, Math.trunc(Number(actionSteps) || 0));
  const saved = details?.checkpoint_action_steps;
  const horizon = details?.chunk_size;
  if (selected > 0) {
    return horizon ? `${selected} of ${horizon}` : String(selected);
  }
  if (saved) {
    return horizon ? `Default ${saved} of ${horizon}` : `Default ${saved}`;
  }
  return 'Checkpoint default';
};

const Detail = ({ label, value }) => (
  <div className="flex items-start justify-between gap-3">
    <dt className="text-gray-500">{label}</dt>
    <dd className="text-right font-medium text-gray-700 break-all">
      {displayValue(value)}
    </dd>
  </div>
);

export default function ModelDetailsPanel({
  serviceType,
  policyPath,
  actionSteps,
}) {
  const backend = serviceType === 'groot' ? 'groot' : 'lerobot';
  const trimmedPath = String(policyPath || '').trim();
  const [state, setState] = useState({
    status: 'idle',
    details: null,
    message: '',
  });

  useEffect(() => {
    if (!trimmedPath) {
      setState({ status: 'idle', details: null, message: '' });
      return undefined;
    }
    if (!trimmedPath.startsWith('/workspace/model/')) {
      setState({
        status: 'unavailable',
        details: null,
        message: 'Details are shown for local /workspace/model checkpoints.',
      });
      return undefined;
    }

    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setState({ status: 'loading', details: null, message: '' });
      try {
        const params = new URLSearchParams({ model_path: trimmedPath });
        const response = await fetch(
          `${API_BASE}/backends/${backend}/model-details?${params.toString()}`,
          { signal: controller.signal }
        );
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || `Model config lookup failed (${response.status})`);
        }
        setState({ status: 'ready', details: data, message: '' });
      } catch (error) {
        if (error.name === 'AbortError') return;
        setState({
          status: 'error',
          details: null,
          message: error.message || 'Model config could not be read.',
        });
      }
    }, 250);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [backend, trimmedPath]);

  const details = state.details;
  const dimensions = details
    ? `state ${displayValue(details.state_dim)} / action ${displayValue(details.action_dim)}`
    : '—';

  return (
    <section
      className="mb-3 rounded-lg border border-blue-100 bg-blue-50/60 p-2.5 text-xs"
      aria-label="Model details"
    >
      <div className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-blue-800">
        <MdInfoOutline size={15} />
        <span>Model Details</span>
      </div>

      {state.status === 'idle' && (
        <p className="text-gray-500">Select a local checkpoint to read its config.</p>
      )}
      {state.status === 'loading' && (
        <p className="text-gray-500">Reading checkpoint config…</p>
      )}
      {(state.status === 'error' || state.status === 'unavailable') && (
        <p className="text-amber-700">{state.message}</p>
      )}
      {state.status === 'ready' && details && (
        <dl className={clsx('grid', 'gap-1.5')}>
          <Detail
            label="Policy"
            value={details.base_model || details.policy_type}
          />
          <Detail label="Chunk / Horizon" value={details.chunk_size} />
          <Detail
            label="Runtime Steps"
            value={runtimeStepsLabel(details, actionSteps)}
          />
          <Detail label="Dimensions" value={dimensions} />
          <Detail
            label="Actions"
            value={details.action_representation}
          />
          <Detail label="Training Steps" value={details.training_steps} />
        </dl>
      )}
    </section>
  );
}
