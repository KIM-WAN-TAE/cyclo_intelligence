"""Regression tests for coordinate separation and acknowledged per-frame output."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.rlt_insertion import InsertionStepController, InsertionRLTInferenceAdapter


class _Feedback:
    def reset(self):
        self.calls = []

    def apply(self, previous, proposal, elapsed):
        self.calls.append((previous.copy(), proposal.copy(), elapsed))
        return proposal


class _Anchor:
    def act(self, measured, previous, elapsed):
        return (previous + .001).astype(np.float32)[None]


class InsertionControllerTests(unittest.TestCase):
    def setUp(self):
        self.q = np.linspace(-1, 1, 16).astype(np.float32)
        self.controller = InsertionStepController(_Anchor(), _Feedback())
        self.controller.reset(self.q)
        self.controller.set_residual(np.full(7, .0001, np.float32))

    def test_hold_left_and_grippers_while_right_receives_anchor_and_residual(self):
        moved_sensor = self.q.copy()
        moved_sensor[:8] += .001
        command = self.controller.step(moved_sensor, self.q[8:15], frame=0)
        np.testing.assert_array_equal(command[:8], self.q[:8])
        self.assertEqual(command[15], self.q[15])
        np.testing.assert_allclose(command[8:15], self.q[8:15] + .0011, atol=1e-7)
        np.testing.assert_array_equal(self.controller.feedback.calls[0][0], self.q[8:15])
        self.assertEqual(self.controller.feedback.calls[0][2], 0.)

    def test_residual_expires_after_ten_steps_and_fresh_update_recovers(self):
        previous = self.q[8:15]
        for frame in range(10):
            command = self.controller.step(self.q, previous, frame=frame)
            previous = command[8:15]
        with self.assertRaisesRegex(ValueError, "expired"):
            self.controller.step(self.q, previous, frame=10)
        self.assertEqual(self.controller.frame, 10)
        self.controller.set_residual(np.zeros(7, np.float32))
        self.controller.step(self.q, previous, frame=10)

    def test_missing_or_out_of_order_acknowledgement_cannot_consume_frame(self):
        for previous, frame in [(None, 0), (np.zeros(16), 0), (np.zeros(7), 1), (np.zeros(7), True)]:
            with self.assertRaises(ValueError):
                self.controller.step(self.q, previous, frame=frame)
            self.assertEqual(self.controller.frame, 0)
            self.assertEqual(len(self.controller.feedback.calls), 0)

    def test_abrupt_anchor_output_is_rejected_transactionally(self):
        self.controller.anchor = SimpleNamespace(act=lambda *args: np.ones((1, 7), np.float32)*10)
        with self.assertRaisesRegex(ValueError, "increment"):
            self.controller.step(self.q, self.q[8:15], frame=0)
        self.assertEqual(self.controller.frame, 0)
        self.assertEqual(self.controller.feedback.calls, [])

    def test_feedback_failure_does_not_consume_frame(self):
        class RejectingFeedback(_Feedback):
            def apply(self, *args):
                self.calls.append('failed')
                raise ValueError('invalid executed command')
        self.controller.feedback = RejectingFeedback()
        self.controller.feedback.reset()
        with self.assertRaisesRegex(ValueError, 'executed command'):
            self.controller.step(self.q, self.q[8:15], frame=0)
        self.assertEqual(self.controller.feedback.calls, [])
        self.assertEqual(self.controller.frame, 0)

    def test_urdf_limit_rejection_does_not_consume_frame(self):
        def reject(command):
            raise ValueError('checkpoint URDF joint limits')
        self.controller.anchor.validate_command = reject
        with self.assertRaisesRegex(ValueError, 'URDF joint limits'):
            self.controller.step(self.q, self.q[8:15], frame=0)
        self.assertEqual(self.controller.feedback.calls, [])
        self.assertEqual(self.controller.frame, 0)

    def test_nonfinite_sensor_or_residual_is_rejected(self):
        for residual in (np.full(7, np.nan), np.full(7, .01), np.zeros(16)):
            with self.assertRaises(ValueError):
                self.controller.set_residual(residual)
        q = self.q.copy();q[0] = np.inf
        with self.assertRaises(ValueError):
            self.controller.step(q, self.q[8:15], frame=0)

    def test_residual_cannot_change_in_middle_of_chunk(self):
        self.controller.step(self.q, self.q[8:15], frame=0)
        with self.assertRaisesRegex(ValueError, 'boundary'):
            self.controller.set_residual(np.zeros(7, np.float32))

    def test_reset_uses_new_measured_hold_and_expires_old_residual(self):
        new = self.q + .3
        self.controller.reset(new)
        with self.assertRaisesRegex(ValueError, 'expired'):
            self.controller.step(new, new[8:15], frame=0)
        self.controller.set_residual(np.zeros(7, np.float32))
        command = self.controller.step(new, new[8:15], frame=0)
        np.testing.assert_array_equal(command[:8], new[:8])

    def test_unexpected_left_arm_motion_does_not_pull_back_to_stale_hold(self):
        changed = self.q.copy()
        changed[0] += .1
        with self.assertRaisesRegex(ValueError, 'Left-arm hold deviation'):
            self.controller.step(changed, self.q[8:15], frame=0)
        self.assertEqual(self.controller.frame, 0)

    def test_residual_bundle_never_falls_back_to_absolute_chunk_decoder(self):
        adapter = InsertionRLTInferenceAdapter.__new__(InsertionRLTInferenceAdapter)
        adapter.execution_status = lambda: {}
        for method in (adapter.get_action, adapter.get_action_tt_rtc):
            with self.assertRaisesRegex(RuntimeError, 'get_action_step'):
                method({})

    def test_ordinary_async_objective_cannot_update_residual_actor(self):
        adapter = InsertionRLTInferenceAdapter.__new__(InsertionRLTInferenceAdapter)
        with self.assertRaisesRegex(ValueError, 'training objective'):
            adapter.set_async_training(True)


if __name__ == '__main__':
    unittest.main()
