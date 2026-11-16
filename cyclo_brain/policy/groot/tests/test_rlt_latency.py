"""Numerical and fail-closed checks for the RLT transfer optimizations."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.rlt_adapter import GR00TRLTInferenceAdapter
from test_rlt_adapter import _TTRTCPolicy, _Shadow


def adapter():
    return GR00TRLTInferenceAdapter(
        _TTRTCPolicy(), _Shadow(), SimpleNamespace(root=Path('.')))


class RLTLatencyTests(unittest.TestCase):
    def test_invalid_context_is_still_rejected(self):
        a = adapter()
        _, info = a.policy.get_action_tt_rtc({}, delay_steps=6)
        original = info['tt_rtc_rlt_context']
        cases = [('token_valid', 'empty'), ('image_token', 'image token')]
        cases += [(k, 'finite') for k in
                  ('tokens', 'proprio', 'reference_actions', 'normalized_committed_prefix')]
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            context = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                       for k, v in original.items()}
            for name, error in cases:
                with self.subTest(device=device, name=name):
                    broken = dict(context)
                    broken[name] = context[name].clone()
                    if broken[name].dtype == torch.bool:
                        broken[name].zero_()
                    else:
                        broken[name].flatten()[0] = float('nan')
                    with self.assertRaisesRegex(RuntimeError, error):
                        a._validate_tt_rtc_rlt_context(broken, delay_steps=6)
            broken = dict(context)
            broken['reference_actions'] = context['reference_actions'].clone()
            broken['reference_actions'][0, 0, 0] += .1
            with self.assertRaisesRegex(RuntimeError, 'exact normalized'):
                a._validate_tt_rtc_rlt_context(broken, delay_steps=6)
            a._validate_tt_rtc_rlt_context(context, delay_steps=6)

    def test_nonfinite_candidate_still_fails_before_decoding(self):
        a = adapter()
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for bad in [float('nan'), float('inf'), -float('inf')]:
                with self.subTest(device=device, value=bad), self.assertRaises(FloatingPointError):
                    a._decode_candidate(torch.full((1, 10, 19), bad, device=device), {})

    def test_request_reports_stage_times_without_changing_output(self):
        a = adapter()
        a.require_tt_rtc_capability = lambda: None
        with self.assertLogs('runtime.rlt_adapter', level='INFO') as captured:
            action, info = a.get_action_tt_rtc(
                {}, committed_action_prefix=np.zeros((1, 6, 19), dtype=np.float32),
                delay_steps=6, action_horizon=16)
        self.assertEqual(action['action'].shape, (1, 10, 19))
        self.assertIn('tt_rtc_vla_reference_action', info)
        self.assertRegex(captured.output[-1],
                         r'vla=\d+\.\d+s validation=\d+\.\d+s mlp_and_decode=\d+\.\d+s total=')



if __name__ == '__main__':
    unittest.main()
