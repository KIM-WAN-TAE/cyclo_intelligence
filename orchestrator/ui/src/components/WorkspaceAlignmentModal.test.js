import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import WorkspaceAlignmentModal from './WorkspaceAlignmentModal';

jest.mock('./FileBrowserModal', () => function MockFileBrowserModal({
  isOpen,
  onFileSelect,
}) {
  if (!isOpen) return null;
  return (
    <button
      type="button"
      onClick={() => onFileSelect({
        full_path: '/workspace/layout_references/custom_head_v1',
        is_directory: true,
      })}
    >
      Choose custom reference package
    </button>
  );
});


const jsonResponse = (body, ok = true, status = 200) => Promise.resolve({
  ok,
  status,
  text: () => Promise.resolve(JSON.stringify(body)),
});

const reference = {
  reference_id: 'task_000388_ep1_seg4_head_v1',
  task: 'Task_000388_OMX_Insert_F2_Intern_MCAP',
  episode: 1,
  segment: '1_4',
  camera: 'head',
  topic: '/camera_head/camera_head/color/image_raw',
  frame_time_s: 18,
  width: 640,
  height: 480,
  video_sha256: 'abc123',
  available: true,
  model_name: 'OMX single-part model',
  distance_estimate: { vertical_cm_per_px: 0.2, quality: 'approximate' },
  package_path: '/opt/supervisor_api/layout_reference_models/task_000388_ep1_seg4_head_v1',
};

const fivePartReference = {
  ...reference,
  reference_id: 'task_700013_ep1_seg0_head_v1',
  model_name: 'OMX five-part model',
  task: 'Task_700013_OMX_Insert_F2_Intern_MCAP',
  segment: '1_0',
  frame_time_s: 1,
  package_path: '/opt/supervisor_api/layout_reference_models/task_700013_ep1_seg0_head_v1',
};

const customReference = {
  ...reference,
  reference_id: 'custom_head_v1',
  model_name: 'Custom operator reference',
  task: 'Task_Custom',
  package_path: '/workspace/layout_references/custom_head_v1',
};

const failedSample = {
  session_id: 'session-1',
  geometry_verdict: 'FAIL',
  overall_verdict: 'FAIL',
  stable_count: 0,
  stable_required: 30,
  metrics: {
    camera: { status: 'PASS', translation_norm_px: 0.12, ecc: 0.996 },
    table: {
      status: 'FAIL',
      vertical_error_cm: -2.44,
      angle_error_deg: -1.73,
      thresholds: { vertical_error_cm_max: 0.6, angle_error_deg_max: 0.3 },
    },
    board: {
      status: 'FAIL',
      vertical_error_cm: -7.34,
      angle_error_deg: -3.25,
      scale_error_pct: 16.8,
      thresholds: {
        vertical_error_cm_max: 1.0,
        angle_error_deg_max: 0.5,
        scale_error_pct_max: 5.0,
      },
    },
  },
  guidance: ['Move the table edge down by 12.2 px in the camera image.'],
  views: {
    alpha: 'data:image/jpeg;base64,alpha',
    checker: 'data:image/jpeg;base64,checker',
    edges: 'data:image/jpeg;base64,edges',
    difference: 'data:image/jpeg;base64,difference',
    live: 'data:image/jpeg;base64,live',
  },
};

describe('WorkspaceAlignmentModal', () => {
  beforeEach(() => {
    global.fetch = jest.fn((url, options = {}) => {
      if (url === '/api/layout/references') {
        return jsonResponse({ references: [reference, fivePartReference] });
      }
      if (url === '/api/layout/references/register') {
        return jsonResponse(customReference);
      }
      if (url === '/api/layout/check/start') {
        return jsonResponse({ session_id: 'session-1', reference_id: reference.reference_id });
      }
      if (url === '/api/layout/check/session-1/sample') {
        return jsonResponse(failedSample);
      }
      if (url === '/api/layout/check/stop') {
        return jsonResponse({ ok: true, session_id: 'session-1' });
      }
      throw new Error(`unexpected fetch: ${url} ${options.method || 'GET'}`);
    });
  });

  afterEach(() => {
    delete global.fetch;
  });

  test('shows the read-only contract and reference identity', async () => {
    render(<WorkspaceAlignmentModal open onClose={jest.fn()} onStatus={jest.fn()} />);

    expect(screen.getByText('READ ONLY')).toBeInTheDocument();
    expect(screen.getByText(/No bag playback/)).toBeInTheDocument();
    expect(await screen.findByRole('option', { name: /OMX single-part model/ })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: /OMX five-part model/ })).toBeInTheDocument();
    expect(screen.getByText(/640×480/)).toBeInTheDocument();
    expect(screen.queryByText('Guidance')).not.toBeInTheDocument();
    expect(screen.queryByText(/Confirm objects/)).not.toBeInTheDocument();
    expect(screen.getAllByRole('button').filter((button) => (
      ['Edge', 'Overlay', 'Reference', 'Live'].includes(button.textContent)
    ))).toHaveLength(4);
  });

  test('samples alignment and separates camera pass from table and board failure', async () => {
    const onStatus = jest.fn();
    render(<WorkspaceAlignmentModal open onClose={jest.fn()} onStatus={onStatus} />);

    await screen.findByRole('option', { name: /OMX single-part model/ });
    fireEvent.click(screen.getByRole('button', { name: 'Start check' }));

    await waitFor(() => {
      expect(onStatus).toHaveBeenCalledWith(expect.objectContaining({
        overall_verdict: 'FAIL',
      }));
    });
    expect(screen.getByText('CAMERA').parentElement).toHaveTextContent('PASS');
    expect(screen.getByText('TABLE').parentElement).toHaveTextContent('FAIL');
    expect(screen.getByText('BOARD').parentElement).toHaveTextContent('FAIL');
    expect(screen.getByText('Toward robot ~2.4 cm')).toBeInTheDocument();
    expect(screen.getByText('Toward robot ~7.3 cm')).toBeInTheDocument();
    expect(screen.getByText('Appears ~16.8% larger')).toBeInTheDocument();
    expect(screen.queryByText(/ px/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        '/api/layout/check/stop',
        expect.objectContaining({ method: 'POST' })
      );
    });
  });

  test('does not request position movement when only the angle is out of tolerance', async () => {
    const angleOnlySample = {
      ...failedSample,
      metrics: {
        ...failedSample.metrics,
        table: {
          ...failedSample.metrics.table,
          vertical_error_cm: -0.45,
          angle_error_deg: -0.74,
        },
      },
    };
    global.fetch.mockImplementation((url, options = {}) => {
      if (url === '/api/layout/references') {
        return jsonResponse({ references: [reference, fivePartReference] });
      }
      if (url === '/api/layout/check/start') {
        return jsonResponse({ session_id: 'session-1', reference_id: reference.reference_id });
      }
      if (url === '/api/layout/check/session-1/sample') return jsonResponse(angleOnlySample);
      if (url === '/api/layout/check/stop') {
        return jsonResponse({ ok: true, session_id: 'session-1' });
      }
      throw new Error(`unexpected fetch: ${url} ${options.method || 'GET'}`);
    });
    render(<WorkspaceAlignmentModal open onClose={jest.fn()} onStatus={jest.fn()} />);

    await screen.findByRole('option', { name: /OMX single-part model/ });
    fireEvent.click(screen.getByRole('button', { name: 'Start check' }));

    const tablePosition = await screen.findByText('Table position');
    await waitFor(() => {
      expect(tablePosition.parentElement.parentElement).toHaveTextContent('Aligned');
      expect(screen.getByText('Counterclockwise ~0.74°')).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        '/api/layout/check/stop',
        expect.objectContaining({ method: 'POST' })
      );
    });
  });

  test('starts the check with a different selected reference model', async () => {
    render(<WorkspaceAlignmentModal open onClose={jest.fn()} onStatus={jest.fn()} />);

    await screen.findByRole('option', { name: /OMX five-part model/ });
    fireEvent.change(screen.getByLabelText('Reference model'), {
      target: { value: fivePartReference.reference_id },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Start check' }));

    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        '/api/layout/check/start',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({ reference_id: fivePartReference.reference_id }),
        })
      );
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Pause' }));
    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        '/api/layout/check/stop',
        expect.objectContaining({ method: 'POST' })
      );
    });
  });

  test('selects and validates a reference model package path', async () => {
    render(<WorkspaceAlignmentModal open onClose={jest.fn()} onStatus={jest.fn()} />);

    await screen.findByRole('option', { name: /OMX single-part model/ });
    fireEvent.click(screen.getByRole('button', { name: 'Browse for reference model folder' }));
    fireEvent.click(screen.getByRole('button', { name: 'Choose custom reference package' }));

    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        '/api/layout/references/register',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({
            package_path: '/workspace/layout_references/custom_head_v1',
          }),
        })
      );
    });
    expect(await screen.findByDisplayValue(customReference.package_path)).toBeInTheDocument();
    expect(screen.getByLabelText('Reference model')).toHaveValue(customReference.reference_id);
  });
});
