"""Fresh inputs, output ownership, and fallback for the velocity CUDA graph."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.trt_cuda_graph import TTVelocityCudaGraph


class Engine:
    def get_tensor_shape(self, name):
        return (1, 4, 8) if name == 'sa_embs' else (1, -1, 8)

    def get_tensor_profile_shape(self, name, index):
        return ((1, 5, 8),) * 3

    def get_tensor_dtype(self, name):
        return 'BF16'

    def create_execution_context(self):
        return object()


class Runner:
    device = 0

    def __init__(self):
        self.engine = Engine()
        self.context = object()

    def __call__(self, sa_embs, vl_embs, timestep, image_mask, backbone_attention_mask):
        return (sa_embs + vl_embs.mean() + timestep.float().mean()
                + image_mask.float().mean() + backbone_attention_mask.float().mean())


def make_forward(runner):
    return lambda **kw: runner(**kw)


class Head:
    training = False
    action_horizon = 3
    action_dim = 8

    def __init__(self, runner):
        self.model = SimpleNamespace(forward=make_forward(runner))

    def _predict_tt_rtc_velocity(self, *, vl_embeds, state_features, actions,
                                 embodiment_id, action_time_codes, dit_time_codes,
                                 backbone_output):
        hidden = torch.cat((state_features, actions), dim=1)
        hidden = hidden + embodiment_id.float().mean() + action_time_codes.float().mean()
        return self.model.forward(sa_embs=hidden, vl_embs=vl_embeds, timestep=dit_time_codes,
                                  image_mask=backbone_output.image_mask,
                                  backbone_attention_mask=backbone_output.backbone_attention_mask)[:, -3:]


def call(function, values):
    vl, state, actions, emb, at, dt, im, valid = values
    return function(vl_embeds=vl, state_features=state, actions=actions,
                    embodiment_id=emb, action_time_codes=at, dit_time_codes=dt,
                    backbone_output=SimpleNamespace(image_mask=im, backbone_attention_mask=valid))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class TTVelocityCudaGraphTests(unittest.TestCase):
    def setUp(self):
        self.stream = torch.cuda.Stream()
        self.scope = torch.cuda.stream(self.stream)
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)
        self.no_grad = torch.no_grad()
        self.no_grad.__enter__()
        self.addCleanup(self.no_grad.__exit__, None, None, None)
        self.runner = Runner()
        self.head = Head(self.runner)
        self.graph = TTVelocityCudaGraph(self.head, self.runner, make_forward)
        self.assertTrue(self.graph.prepare())
        self.values = [v.clone() for v in self.graph.inputs]
        self.addCleanup(self.stream.synchronize)

    def test_refreshes_every_input_and_preserves_previous_output(self):
        previous = call(self.graph, self.values)
        saved = previous.clone()
        for value in self.values:
            if value.dtype == torch.bool:
                value.logical_not_()
            else:
                value.add_(2)
            torch.testing.assert_close(call(self.graph, self.values),
                                       call(self.head._predict_tt_rtc_velocity, self.values), rtol=0, atol=0)
        torch.testing.assert_close(previous, saved, rtol=0, atol=0)
        self.assertEqual(self.graph.replay_count, 9)
        self.assertIsNot(self.graph.graph_runner.context, self.runner.context)

    def test_changed_shape_dtype_or_stream_uses_eager_context(self):
        shape_changed = list(self.values)
        shape_changed[0] = torch.ones(1, 7, 8, device='cuda', dtype=torch.bfloat16)
        dtype_changed = [v.double() if v.is_floating_point() else v for v in self.values]
        for values in [shape_changed, dtype_changed]:
            torch.testing.assert_close(call(self.graph, values), call(self.head._predict_tt_rtc_velocity, values))
        self.stream.synchronize()
        other = torch.cuda.Stream()
        with torch.cuda.stream(other):
            torch.testing.assert_close(call(self.graph, self.values), call(self.head._predict_tt_rtc_velocity, self.values))
        other.synchronize()
        self.assertEqual(self.graph.fallback_count, 3)
        self.assertEqual(self.graph.replay_count, 0)
        call(self.graph, self.values)
        self.assertEqual(self.graph.replay_count, 1)

    def test_capture_failure_restores_forward_and_disabled_mode_falls_back(self):
        failed = TTVelocityCudaGraph(self.head, self.runner, make_forward)
        original = self.head.model.forward
        with patch('torch.cuda.graph', side_effect=RuntimeError('unsupported capture')):
            self.assertFalse(failed.prepare())
        self.assertIs(self.head.model.forward, original)
        torch.testing.assert_close(call(failed, self.values), call(self.head._predict_tt_rtc_velocity, self.values))
        self.graph.enabled = False
        call(self.graph, self.values)
        self.assertEqual(self.graph.replay_count, 0)

    def test_training_or_gradient_enabled_calls_use_original(self):
        self.head.training = True
        call(self.graph, self.values)
        self.head.training = False
        with torch.enable_grad():
            call(self.graph, self.values)
        self.assertEqual(self.graph.fallback_count, 2)
        self.assertEqual(self.graph.replay_count, 0)


if __name__ == '__main__':
    unittest.main()
