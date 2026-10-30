// Copyright 2025 ROBOTIS CO., LTD.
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

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import clsx from 'clsx';
import {
  MdCheckCircle,
  MdClose,
  MdError,
  MdFolderOpen,
  MdHelp,
  MdPause,
  MdPlayArrow,
  MdRefresh,
  MdVisibility,
} from 'react-icons/md';
import FileBrowserModal from './FileBrowserModal';


const API_BASE = '/api/layout';
const SAMPLE_INTERVAL_MS = 500;
const REFERENCE_MODEL_ROOT = '/opt/supervisor_api/layout_reference_models';

const VIEW_OPTIONS = [
  ['edges', 'Edge'],
  ['alpha', 'Overlay'],
  ['reference', 'Reference'],
  ['live', 'Live'],
];

async function readJson(response) {
  const text = await response.text();
  let body = {};
  try {
    body = text ? JSON.parse(text) : {};
  } catch {
    body = { detail: text };
  }
  if (!response.ok) {
    throw new Error(body.detail || body.message || `request failed (${response.status})`);
  }
  return body;
}

function verdictColor(status) {
  if (status === 'PASS') return 'text-emerald-700 bg-emerald-50 border-emerald-200';
  if (status === 'FAIL') return 'text-red-700 bg-red-50 border-red-200';
  return 'text-amber-700 bg-amber-50 border-amber-200';
}

function VerdictIcon({ status, size = 18 }) {
  if (status === 'PASS') return <MdCheckCircle size={size} />;
  if (status === 'FAIL') return <MdError size={size} />;
  return <MdHelp size={size} />;
}

function GateBadge({ label, status }) {
  return (
    <div className={clsx(
      'flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-sm font-semibold',
      verdictColor(status)
    )}>
      <VerdictIcon status={status} />
      <span>{label}</span>
      <span>{status || 'UNKNOWN'}</span>
    </div>
  );
}

function MetricRow({ label, value, threshold, status }) {
  return (
    <div className="grid grid-cols-[1fr_auto] gap-3 py-1.5 border-b border-gray-100 last:border-0 text-sm">
      <div>
        <div className="font-medium text-gray-700">{label}</div>
        {threshold && <div className="text-xs text-gray-400">PASS {threshold}</div>}
      </div>
      <div className={clsx('font-mono font-semibold self-center', {
        'text-emerald-600': status === 'PASS',
        'text-red-600': status === 'FAIL',
        'text-amber-600': status !== 'PASS' && status !== 'FAIL',
      })}>
        {value}
      </div>
    </div>
  );
}

function formatDistance(value, status) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return '—';
  if (status === 'PASS') return 'Aligned';
  const direction = numeric < 0 ? 'Toward robot' : 'Away from robot';
  return `${direction} ~${Math.abs(numeric).toFixed(1)} cm`;
}

function formatRotation(value, status) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return '—';
  if (status === 'PASS') return 'Aligned';
  const direction = numeric < 0 ? 'Counterclockwise' : 'Clockwise';
  return `${direction} ~${Math.abs(numeric).toFixed(2)}°`;
}

function formatScale(value, status) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return '—';
  if (status === 'PASS') return 'Aligned';
  const comparison = numeric > 0 ? 'larger' : 'smaller';
  return `Appears ~${Math.abs(numeric).toFixed(1)}% ${comparison}`;
}

function metricStatus(value, threshold, groupStatus) {
  if (groupStatus === 'UNKNOWN') return 'UNKNOWN';
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 'UNKNOWN';
  return Math.abs(numeric) <= threshold ? 'PASS' : 'FAIL';
}

function parentDirectory(path) {
  const normalized = String(path || '').replace(/\/+$/, '');
  const separator = normalized.lastIndexOf('/');
  if (separator <= 0) return '/';
  return normalized.slice(0, separator);
}

export default function WorkspaceAlignmentModal({ open, onClose, onStatus }) {
  const [references, setReferences] = useState([]);
  const [referenceId, setReferenceId] = useState('');
  const [sessionId, setSessionId] = useState('');
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [registeringReference, setRegisteringReference] = useState(false);
  const [showReferenceBrowser, setShowReferenceBrowser] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [view, setView] = useState('alpha');
  const timerRef = useRef(null);
  const runningRef = useRef(false);

  const stopTimer = useCallback(() => {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const stopSession = useCallback(async ({ notify = true } = {}) => {
    runningRef.current = false;
    setRunning(false);
    stopTimer();
    if (sessionId) {
      try {
        await fetch(`${API_BASE}/check/stop`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId }),
        });
      } catch {
        // Closing a read-only subscription is best-effort; the backend expires it.
      }
    }
    setSessionId('');
    if (notify && onStatus) onStatus(result);
  }, [onStatus, result, sessionId, stopTimer]);

  useEffect(() => {
    if (!open) return undefined;
    let cancelled = false;
    setError('');
    fetch(`${API_BASE}/references`)
      .then(readJson)
      .then((data) => {
        if (cancelled) return;
        const items = data.references || [];
        setReferences(items);
        setReferenceId((current) => (
          items.some((item) => item.reference_id === current)
            ? current
            : items[0]?.reference_id || ''
        ));
      })
      .catch((requestError) => {
        if (!cancelled) setError(requestError.message);
      });
    return () => { cancelled = true; };
  }, [open]);

  useEffect(() => () => {
    runningRef.current = false;
    stopTimer();
  }, [stopTimer]);

  useEffect(() => {
    if (!open) {
      setShowReferenceBrowser(false);
      if (sessionId) stopSession({ notify: false });
    }
  }, [open, sessionId, stopSession]);

  const selectedReference = useMemo(
    () => references.find((item) => item.reference_id === referenceId),
    [referenceId, references]
  );

  const selectReference = useCallback((nextReferenceId) => {
    setReferenceId(nextReferenceId);
    setResult(null);
    setError('');
    if (onStatus) onStatus(null);
  }, [onStatus]);

  const handleReferencePackageSelect = useCallback(async (item) => {
    const packagePath = item?.full_path || '';
    setShowReferenceBrowser(false);
    if (!packagePath || runningRef.current) return;
    setRegisteringReference(true);
    setError('');
    try {
      const response = await fetch(`${API_BASE}/references/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ package_path: packagePath }),
      });
      const registered = await readJson(response);
      setReferences((current) => [
        ...current.filter((entry) => entry.reference_id !== registered.reference_id),
        registered,
      ]);
      selectReference(registered.reference_id);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setRegisteringReference(false);
    }
  }, [selectReference]);

  const sample = useCallback(async (activeSessionId) => {
    if (!runningRef.current) return;
    try {
      const response = await fetch(`${API_BASE}/check/${activeSessionId}/sample`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await readJson(response);
      if (!runningRef.current) return;
      setResult(data);
      setError('');
      if (onStatus) onStatus(data);
      timerRef.current = setTimeout(() => sample(activeSessionId), SAMPLE_INTERVAL_MS);
    } catch (requestError) {
      runningRef.current = false;
      setRunning(false);
      setError(requestError.message);
    }
  }, [onStatus]);

  const startSession = useCallback(async () => {
    if (!referenceId || busy) return;
    setBusy(true);
    setError('');
    setResult(null);
    try {
      const response = await fetch(`${API_BASE}/check/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reference_id: referenceId }),
      });
      const data = await readJson(response);
      setSessionId(data.session_id);
      runningRef.current = true;
      setRunning(true);
      sample(data.session_id);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }, [busy, referenceId, sample]);

  const handleClose = useCallback(async () => {
    setShowReferenceBrowser(false);
    await stopSession();
    onClose();
  }, [onClose, stopSession]);

  if (!open) return null;

  const metrics = result?.metrics || {};
  const cameraStatus = metrics.camera?.status || 'UNKNOWN';
  const tableStatus = metrics.table?.status || 'UNKNOWN';
  const boardStatus = metrics.board?.status || 'UNKNOWN';
  const tablePositionThreshold = Number(
    metrics.table?.thresholds?.vertical_error_cm_max ?? 0.6
  );
  const tableAngleThreshold = Number(
    metrics.table?.thresholds?.angle_error_deg_max ?? 0.3
  );
  const boardPositionThreshold = Number(
    metrics.board?.thresholds?.vertical_error_cm_max ?? 1.0
  );
  const boardAngleThreshold = Number(
    metrics.board?.thresholds?.angle_error_deg_max ?? 0.5
  );
  const boardScaleThreshold = Number(
    metrics.board?.thresholds?.scale_error_pct_max ?? 5.0
  );
  const tablePositionStatus = metricStatus(
    metrics.table?.vertical_error_cm, tablePositionThreshold, tableStatus
  );
  const tableAngleStatus = metricStatus(
    metrics.table?.angle_error_deg, tableAngleThreshold, tableStatus
  );
  const boardPositionStatus = metricStatus(
    metrics.board?.vertical_error_cm, boardPositionThreshold, boardStatus
  );
  const boardAngleStatus = metricStatus(
    metrics.board?.angle_error_deg, boardAngleThreshold, boardStatus
  );
  const boardScaleStatus = metricStatus(
    metrics.board?.scale_error_pct, boardScaleThreshold, boardStatus
  );
  const overallStatus = result?.overall_verdict || 'UNKNOWN';
  const referenceImage = referenceId
    ? `${API_BASE}/references/${encodeURIComponent(referenceId)}/image`
    : '';
  let displayedImage = result?.views?.[view] || referenceImage;
  if (view === 'reference') displayedImage = referenceImage;
  const referenceBrowserPath = selectedReference?.package_path
    ? parentDirectory(selectedReference.package_path)
    : REFERENCE_MODEL_ROOT;

  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/60 p-3">
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="workspace-alignment-title"
        className="w-full max-w-6xl max-h-[96vh] overflow-hidden rounded-xl bg-white shadow-2xl flex flex-col"
      >
        <div className="flex items-center justify-between gap-4 px-5 py-3 border-b border-gray-200 bg-slate-50">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <MdVisibility className="text-cyan-700" size={23} />
              <h2 id="workspace-alignment-title" className="font-bold text-lg text-gray-900">
                Workspace Alignment
              </h2>
              <span className="text-xs font-semibold text-cyan-800 bg-cyan-100 rounded px-2 py-0.5">
                READ ONLY
              </span>
            </div>
            <p className="text-xs text-gray-500 mt-0.5">
              No bag playback, policy execution, RobotClient, or command publisher
            </p>
          </div>
          <button
            type="button"
            onClick={handleClose}
            className="w-9 h-9 rounded-md flex items-center justify-center text-gray-600 hover:bg-gray-200"
            aria-label="Close workspace alignment"
          >
            <MdClose size={22} />
          </button>
        </div>

        <div className="flex flex-wrap gap-2 px-5 py-3 border-b border-gray-200">
          <GateBadge label="CAMERA" status={cameraStatus} />
          <GateBadge label="TABLE" status={tableStatus} />
          <GateBadge label="BOARD" status={boardStatus} />
          <div className="flex-grow" />
          <GateBadge label="OVERALL" status={overallStatus} />
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto p-4 grid grid-cols-1 lg:grid-cols-[minmax(0,2fr)_minmax(310px,1fr)] gap-4">
          <section className="min-w-0">
            <div className="bg-black rounded-lg overflow-hidden aspect-[4/3] flex items-center justify-center">
              {displayedImage ? (
                <img
                  src={displayedImage}
                  alt={`${view} workspace alignment`}
                  className="w-full h-full object-contain"
                />
              ) : (
                <div className="text-gray-400 text-sm">Start check to capture the live head frame</div>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5 mt-2">
              {VIEW_OPTIONS.map(([key, label]) => (
                <button
                  type="button"
                  key={key}
                  onClick={() => setView(key)}
                  className={clsx(
                    'px-2.5 py-1.5 rounded-md text-xs font-semibold border transition-colors',
                    view === key
                      ? 'bg-cyan-700 text-white border-cyan-700'
                      : 'bg-white text-gray-600 border-gray-300 hover:bg-gray-50'
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="text-xs text-gray-500 mt-2">
              Cyan: recorded reference · Red: live · White: coincident edge · Green box: robot-fixed anchor
            </div>
          </section>

          <aside className="space-y-3">
            <div className="rounded-lg border border-gray-200 p-3">
              <label
                htmlFor="workspace-reference-model-path"
                className="block text-xs font-semibold text-gray-500 mb-1"
              >
                Reference model path
              </label>
              <div className="flex items-start gap-2">
                <textarea
                  id="workspace-reference-model-path"
                  readOnly
                  rows={2}
                  value={selectedReference?.package_path || ''}
                  placeholder="Select a reference model package"
                  className="flex-1 min-w-0 resize-none border border-gray-300 rounded-md px-2 py-2 text-xs font-mono bg-gray-50"
                />
                <button
                  type="button"
                  onClick={() => setShowReferenceBrowser(true)}
                  disabled={running || registeringReference}
                  className="flex items-center justify-center w-9 h-9 text-blue-500 bg-gray-200 rounded-md hover:text-blue-700 disabled:opacity-50 disabled:cursor-not-allowed shrink-0"
                  aria-label="Browse for reference model folder"
                  title="Select a folder containing manifest.json"
                >
                  <MdFolderOpen className="w-5 h-5" />
                </button>
              </div>
              <label
                htmlFor="workspace-reference-model"
                className="block text-xs font-semibold text-gray-500 mt-2 mb-1"
              >
                Reference model
              </label>
              <select
                id="workspace-reference-model"
                value={referenceId}
                disabled={running || registeringReference}
                onChange={(event) => selectReference(event.target.value)}
                className="w-full border border-gray-300 rounded-md px-2 py-2 text-sm bg-white disabled:bg-gray-100"
              >
                {references.map((item) => (
                  <option key={item.reference_id} value={item.reference_id}>
                    {item.model_name || item.task} · ep{item.episode} · {item.segment}
                  </option>
                ))}
              </select>
              {selectedReference && (
                <div className="mt-2 text-xs text-gray-500 space-y-0.5">
                  <div>{selectedReference.width}×{selectedReference.height} · {selectedReference.topic}</div>
                  <div className="font-mono truncate" title={selectedReference.video_sha256}>
                    SHA {selectedReference.video_sha256}
                  </div>
                  {!selectedReference.available && (
                    <div className="text-red-600 font-semibold">Reference video is not mounted</div>
                  )}
                  {registeringReference && (
                    <div className="text-cyan-700 font-semibold">Validating reference package…</div>
                  )}
                </div>
              )}
            </div>

            <div className="rounded-lg border border-gray-200 p-3">
              <div className="font-semibold text-sm text-gray-800 mb-1">Metrics</div>
              <MetricRow
                label="Camera / robot pose"
                value={cameraStatus === 'PASS'
                  ? 'Matched'
                  : cameraStatus === 'FAIL'
                    ? 'Restore reference pose'
                    : '—'}
                status={cameraStatus}
              />
              <MetricRow
                label="Table position"
                value={formatDistance(metrics.table?.vertical_error_cm, tablePositionStatus)}
                threshold={`within ~${tablePositionThreshold.toFixed(1)} cm`}
                status={tablePositionStatus}
              />
              <MetricRow
                label="Table angle error"
                value={formatRotation(metrics.table?.angle_error_deg, tableAngleStatus)}
                threshold={`±${tableAngleThreshold.toFixed(2)}°`}
                status={tableAngleStatus}
              />
              <MetricRow
                label="Foam board position"
                value={formatDistance(metrics.board?.vertical_error_cm, boardPositionStatus)}
                threshold={`within ~${boardPositionThreshold.toFixed(1)} cm`}
                status={boardPositionStatus}
              />
              <MetricRow
                label="Board angle error"
                value={formatRotation(metrics.board?.angle_error_deg, boardAngleStatus)}
                threshold={`±${boardAngleThreshold.toFixed(2)}°`}
                status={boardAngleStatus}
              />
              <MetricRow
                label="Foam board scale"
                value={formatScale(metrics.board?.scale_error_pct, boardScaleStatus)}
                threshold={`±${boardScaleThreshold.toFixed(1)}%`}
                status={boardScaleStatus}
              />
              <div className="pt-2 text-xs text-gray-400">
                Distances are approximate scene-scale estimates.
              </div>
            </div>

          </aside>
        </div>

        {error && (
          <div className="mx-4 mb-3 rounded-md bg-red-50 border border-red-200 px-3 py-2 text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3 px-5 py-3 bg-gray-50 border-t border-gray-200">
          <div className="font-semibold text-sm text-gray-700">
            Stable frames {result?.stable_count || 0}/{result?.stable_required || 30}
          </div>
          <div className="h-2 flex-1 min-w-[120px] rounded-full bg-gray-200 overflow-hidden">
            <div
              className="h-full bg-emerald-500 transition-all"
              style={{ width: `${Math.min(100, ((result?.stable_count || 0) / 30) * 100)}%` }}
            />
          </div>
          {!running ? (
            <button
              type="button"
              disabled={busy || registeringReference || !referenceId || selectedReference?.available === false}
              onClick={startSession}
              className="h-10 px-4 rounded-md bg-cyan-700 text-white font-semibold flex items-center gap-1.5 hover:bg-cyan-800 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {result ? <MdRefresh size={19} /> : <MdPlayArrow size={20} />}
              {busy ? 'Starting…' : result ? 'Recheck' : 'Start check'}
            </button>
          ) : (
            <button
              type="button"
              onClick={() => stopSession()}
              className="h-10 px-4 rounded-md bg-gray-700 text-white font-semibold flex items-center gap-1.5 hover:bg-gray-800"
            >
              <MdPause size={19} />
              Pause
            </button>
          )}
          <button
            type="button"
            onClick={handleClose}
            className="h-10 px-4 rounded-md border border-gray-300 bg-white text-gray-700 font-semibold hover:bg-gray-100"
          >
            Close
          </button>
        </div>
      </div>
      <FileBrowserModal
        isOpen={showReferenceBrowser}
        onClose={() => setShowReferenceBrowser(false)}
        onFileSelect={handleReferencePackageSelect}
        title="Select reference model folder"
        selectButtonText="Select"
        allowDirectorySelect={true}
        allowFileSelect={false}
        targetFileName="manifest.json"
        targetFileLabel="Reference manifest"
        initialPath={referenceBrowserPath}
        defaultPath={referenceBrowserPath}
        homePath={REFERENCE_MODEL_ROOT}
        zIndexClass="z-[90]"
      />
    </div>
  );
}
