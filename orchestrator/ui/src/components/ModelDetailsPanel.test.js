import { render, screen } from '@testing-library/react';
import ModelDetailsPanel, { runtimeStepsLabel } from './ModelDetailsPanel';

const DETAILS = {
  policy_type: 'groot',
  base_model: 'nvidia/GR00T-N1.7-3B',
  chunk_size: 40,
  checkpoint_action_steps: 8,
  action_dim: 16,
  state_dim: 16,
  camera_keys: [
    'observation.images.rgb.cam_head',
    'observation.images.rgb.cam_left_wrist',
    'observation.images.rgb.cam_right_wrist',
  ],
  image_size: [256, 256],
  action_representation: 'absolute',
  training_steps: 80000,
};

describe('ModelDetailsPanel', () => {
  beforeEach(() => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => DETAILS,
    });
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  test('reads and displays the selected checkpoint config', async () => {
    render(
      <ModelDetailsPanel
        serviceType="lerobot"
        policyPath="/workspace/model/lerobot/example/pretrained_model"
        actionSteps={0}
      />
    );

    expect(await screen.findByText('nvidia/GR00T-N1.7-3B')).toBeInTheDocument();
    expect(screen.getByText('Default 8 of 40')).toBeInTheDocument();
    expect(screen.getByText('state 16 / action 16')).toBeInTheDocument();
    expect(screen.queryByText('Cameras')).not.toBeInTheDocument();
    expect(screen.queryByText('Model Image')).not.toBeInTheDocument();
    expect(global.fetch).toHaveBeenCalledWith(
      '/api/backends/lerobot/model-details?model_path=%2Fworkspace%2Fmodel%2Flerobot%2Fexample%2Fpretrained_model',
      expect.objectContaining({ signal: expect.anything() })
    );
  });

  test('formats a UI override against the loaded horizon', () => {
    expect(runtimeStepsLabel(DETAILS, 12)).toBe('12 of 40');
    expect(runtimeStepsLabel(DETAILS, 0)).toBe('Default 8 of 40');
  });
});
