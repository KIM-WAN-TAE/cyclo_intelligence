"""Exercise typed features and acknowledgement boundaries without a robot."""
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_process.protocol import EngineCommandResponse, response_from_message, response_to_message_kwargs
from main_runtime.insertion_execution import NativeInsertionExecution


class InsertionExecutionTests(unittest.TestCase):
    def executor(self, physical=False):
        native = NativeInsertionExecution.__new__(NativeInsertionExecution)
        native.physical = physical
        native.active = True
        native.pending = None
        native.max_context_age_s = 1.5
        native.next_due = 0.
        native.last_tag = 'cyclo-rlt:test:0'
        native.last_sent_at = time.monotonic()
        native.last_command = np.zeros(16)
        native.frame_work_max_s = 0.
        native.session_id = 'test'
        native.command_count = 0
        native.virtual_q = np.zeros(16, np.float32)
        native.virtual_executed = np.zeros(7)
        native.robot = Mock()
        native.robot.get_joint_positions.return_value = {
            'follower_arm_left': np.zeros(8), 'follower_arm_right': np.zeros(8)}
        native.robot.get_joint_timestamp.return_value = time.time()
        native.robot.get_executed_command.return_value = np.zeros(8)
        native.controller = SimpleNamespace(frame=1, step=Mock(return_value=np.zeros(16)))
        return native

    def context(self, **fields):
        return EngineCommandResponse(success=True, action_domain='insertion_features',
            rlt_z_rl=[0.]*2048, rlt_reference_actions=[0.]*160,
            rlt_context_time_ns=time.time_ns(), **fields)

    def test_feature_wire_roundtrip_has_no_joint_action_payload(self):
        response = self.context()
        decoded = response_from_message(SimpleNamespace(**response_to_message_kwargs(response)))
        self.assertEqual(decoded.action_domain, 'insertion_features')
        self.assertEqual((len(decoded.rlt_z_rl),len(decoded.rlt_reference_actions)), (2048,160))
        self.assertEqual((decoded.chunk_size, decoded.action_list), (0, []))
        native = self.executor()
        native.accept_context(decoded)
        self.assertEqual(native.pending[0].shape, (1,2048))

    def test_context_rejects_stale_malformed_and_absolute_joint_payloads(self):
        for field, value in [('rlt_context_time_ns',time.time_ns()-2_000_000_000),
                             ('rlt_z_rl',[0.]*16), ('rlt_reference_actions',[float('nan')]*160),
                             ('action_domain','physical')]:
            response = self.context()
            setattr(response, field, value)
            with self.assertRaises(ValueError):
                self.executor().accept_context(response)

    def test_unconsumed_features_cannot_be_overwritten(self):
        native = self.executor()
        native.accept_context(self.context())
        with self.assertRaisesRegex(RuntimeError, 'Unconsumed'):
            native.accept_context(self.context())

    def test_physical_waits_for_the_last_command_tag_without_advancing_frame(self):
        native = self.executor(True)
        native.robot.get_executed_command.side_effect = RuntimeError('Executed command acknowledgement is pending for the last insertion command')
        self.assertIsNone(native.tick())
        native.controller.step.assert_not_called()
        native.robot.get_executed_command.assert_called_once_with('arm_right',max_age_s=.2,expected_tag=native.last_tag)
        native.last_sent_at -= .3
        with self.assertRaisesRegex(RuntimeError, 'acknowledgement'):
            native.tick()

    def test_missing_measurement_or_feedback_prevents_command_generation(self):
        native = self.executor(True)
        native.robot.get_joint_timestamp.return_value = time.time()-1
        with self.assertRaisesRegex(RuntimeError, 'measured joint feedback'):
            native.tick()
        native.controller.step.assert_not_called()
        native.robot.get_joint_timestamp.return_value = time.time()
        native.robot.get_executed_command.side_effect = RuntimeError('Executed command feedback is stale')
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            native.tick()
        native.controller.step.assert_not_called()

    def test_preview_uses_virtual_feedback_and_never_publishes_a_robot_command(self):
        native = self.executor()
        native.controller.step.return_value[8:15] = .001
        command, tag = native.tick()
        native.robot.get_executed_command.assert_not_called()
        native.robot.publish_action.assert_not_called()
        np.testing.assert_array_equal(native.virtual_executed, command[8:15])
        self.assertEqual(tag, 'cyclo-rlt:test:1')

    def test_missing_refill_stops_at_ten_frame_boundary(self):
        native = self.executor()
        native.controller.frame = 10
        with self.assertRaisesRegex(RuntimeError, 'refill missed'):
            native.tick()
        native.controller.step.assert_not_called()

    def test_short_refill_jitter_holds_without_reusing_residual_or_advancing_frame(self):
        native = self.executor()
        native.controller.frame = 10
        native.next_due = time.monotonic()-.01
        self.assertIsNone(native.tick())
        native.controller.step.assert_not_called()
        self.assertEqual(native.controller.frame, 10)
        native.next_due = time.monotonic()-.08
        with self.assertRaisesRegex(RuntimeError, 'refill missed'):
            native.tick()

    def test_preview_reset_never_reads_or_commands_the_physical_robot(self):
        native = self.executor()
        native.preview_reset = np.linspace(-.1,.1,16,dtype=np.float32)
        native.robot.get_joint_positions.side_effect = AssertionError('Physical state read during virtual reset')
        native.controller.reset = Mock()
        native.pending = object()
        native.activate()
        np.testing.assert_array_equal(native.virtual_q, native.preview_reset)
        native.robot.publish_action.assert_not_called()

    def test_incompatible_physical_start_pose_is_rejected_before_command_generation(self):
        native = self.executor(True)
        native.center = np.full(16,1.,np.float32)
        native.scale = np.full(16,.03,np.float32)
        native.controller.reset = Mock()
        native.pending = object()
        with self.assertRaisesRegex(ValueError, 'outside the insertion training range'):
            native.activate()
        native.controller.reset.assert_not_called()
        native.controller.step.assert_not_called()
        native.robot.publish_action.assert_not_called()

    def test_large_physical_increment_is_rejected_before_publish(self):
        native = self.executor(True)
        native.controller.step.return_value[8] = .02
        with self.assertRaisesRegex(RuntimeError, 'conservative robot limit'):
            native.tick()
        native.robot.publish_action.assert_not_called()

    def test_entry_preflight_names_each_bad_joint_without_resetting_or_publishing(self):
        native = self.executor(True)
        native.center = np.zeros(16, np.float32)
        native.scale = np.full(16, .03, np.float32)
        native.robot.get_joint_positions.return_value['follower_arm_right'][[0, 5]] = [.21, .29]
        with self.assertRaisesRegex(ValueError, 'right joint 1:.*right joint 6:'):
            native.validate_entry_pose()
        native.controller.step.assert_not_called()
        native.robot.publish_action.assert_not_called()
        self.assertEqual(native.controller.frame, 1)

    def test_entry_can_activate_after_pose_is_corrected(self):
        native = self.executor(True)
        native.center = np.zeros(16, np.float32)
        native.scale = np.full(16, .03, np.float32)
        native.controller.reset = Mock()
        native.pending = object()
        native.active = False
        right = native.robot.get_joint_positions.return_value['follower_arm_right']
        right[5] = .29
        with self.assertRaises(ValueError):
            native.validate_entry_pose()
        right[5] = .1
        native.activate()
        self.assertTrue(native.active)
        native.controller.reset.assert_called_once()
        native.robot.publish_action.assert_not_called()

    def test_base_handoff_limits_every_joint_increment_and_preserves_closed_gripper(self):
        native = self.executor()
        native.last_command[15] = .9
        chunk = np.full((32,16), .1)
        result = native.handoff_to_base(chunk)
        ramp_length = len(result)-31
        path = np.concatenate((native.last_command[None],result[:ramp_length]))
        self.assertLessEqual(float(np.abs(np.diff(path,axis=0)).max()),.25/15+1e-12)
        np.testing.assert_array_equal(result[:,15], .9)


if __name__ == '__main__':
    unittest.main()
