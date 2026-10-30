#!/usr/bin/env python3

from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

robot_client_stub = types.ModuleType("robot_client")
robot_client_stub.RobotClient = object
sys.modules.setdefault("robot_client", robot_client_stub)

from main_runtime.control_loop import ControlLoop  # noqa: E402
from main_runtime.tt_rtc_timeline import TTActionTimeline  # noqa: E402
from action_chunk_processing import ActionChunkProcessor  # noqa: E402


class FakeProcessor:
    output_hz = 100.0

    def __init__(self, actions=None, buffer_size=100) -> None:
        self._actions = list(actions or [])
        self.buffer_size = buffer_size
        self.clear_count = 0
        self.pushed_chunks = []
        self.scheduled_delays = []
        self.align_flags = []

    def pop_action(self):
        if self._actions:
            return self._actions.pop(0)
        return None

    def clear(self) -> None:
        self.clear_count += 1
        self._actions.clear()
        self.buffer_size = 0

    def push_actions(self, chunk, scheduled_start_delay_s=None, align=True):
        data = np.asarray(chunk, dtype=np.float64)
        self.pushed_chunks.append(data.copy())
        self.scheduled_delays.append(scheduled_start_delay_s)
        self.align_flags.append(bool(align))
        self.buffer_size += len(data)
        return len(data)


class FakeRobot:
    def __init__(self) -> None:
        self.commands = []
        self.previews = []
        self.idles = []
        self.syncs = []
        self.holds = []
        self.handoff_requests = []
        self.action_keys = ["arm"]

    def publish_action(self, action, action_keys) -> None:
        self.commands.append((np.asarray(action).copy(), list(action_keys)))

    def publish_action_preview(self, action, action_keys) -> None:
        self.previews.append((np.asarray(action).copy(), list(action_keys)))

    def publish_idle_action(self, action_keys) -> None:
        self.idles.append(list(action_keys))

    def publish_initial_pose_sync(
        self,
        action,
        action_keys,
        minimum_duration_s=5.0,
        maximum_duration_s=60.0,
    ) -> float:
        self.syncs.append((
            np.asarray(action).copy(),
            list(action_keys),
            minimum_duration_s,
            maximum_duration_s,
        ))
        return 8.0

    def publish_current_pose_hold(self, action_keys, duration_s=0.1) -> None:
        self.holds.append((list(action_keys), duration_s))

    def build_policy_handoff_ramp(
        self,
        action,
        action_keys,
        sample_hz=15.0,
        maximum_duration_s=60.0,
    ):
        target = np.asarray(action, dtype=np.float64)
        self.handoff_requests.append((
            target.copy(),
            list(action_keys),
            float(sample_hz),
            float(maximum_duration_s),
        ))
        return np.stack((np.zeros_like(target), target)), 0.5

    def close(self) -> None:
        pass


class FakeRequester:
    def __init__(self, response) -> None:
        self.response = response
        self.calls = []
        self.keyword_calls = []

    def get_action(
        self,
        task_instruction,
        action_policy_mode="base",
        action_request_mode="async",
        **_kwargs,
    ):
        self.calls.append((task_instruction, action_policy_mode))
        self.keyword_calls.append({
            "action_request_mode": action_request_mode,
            **_kwargs,
        })
        return self.response


class ControlLoopSafetyTests(unittest.TestCase):
    def _make_loop(self, processor: FakeProcessor, robot: FakeRobot) -> ControlLoop:
        loop = ControlLoop(requester=object())
        loop._running = True
        loop._robot = robot
        loop._processor = processor
        loop._action_keys = ["arm"]
        return loop

    def test_insertion_start_preflight_failure_keeps_vla_running_and_queue_untouched(self):
        action = np.zeros(16)
        processor = FakeProcessor(actions=[action])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._rlt_enabled = True
        loop._action_request_mode = 'tt_rtc'
        loop._native_insertion = SimpleNamespace(
            active=False,
            validate_entry_pose=Mock(side_effect=ValueError('right joint 6 outside range')),
        )
        generation = loop._generation
        success, message = loop.set_action_policy('rlt', allow_robot_rlt=True)
        self.assertFalse(success)
        self.assertIn('VLA inference remains active', message)
        self.assertIn('right joint 6', message)
        self.assertTrue(loop._running)
        self.assertEqual(loop._generation, generation)
        self.assertIsNone(loop._pending_action_policy_mode)
        self.assertEqual(processor.clear_count, 0)
        self.assertEqual(len(processor._actions), 1)
        self.assertIsNone(loop.tt_rtc_failure_reason)
        self.assertEqual(robot.commands, [])

    def test_insertion_pose_change_during_feature_request_rejects_switch_without_pausing(self):
        from main_runtime.insertion_loop import tick

        processor = FakeProcessor(actions=[np.zeros(16)])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        loop._pending_action_policy_mode = 'rlt'
        loop._pending_rlt_robot_override = True
        native = SimpleNamespace(
            active=False, pending=object(), activation_at=0.,
            activate=Mock(side_effect=ValueError('pose changed during inference')),
            stop=Mock(),
        )
        loop._native_insertion = native
        self.assertFalse(tick(loop))
        native.stop.assert_called_once()
        self.assertTrue(loop._running)
        self.assertEqual(loop._active_action_policy_mode, 'base')
        self.assertIsNone(loop._pending_action_policy_mode)
        self.assertFalse(loop._active_rlt_robot_override)
        self.assertEqual(processor.clear_count, 0)
        self.assertEqual(len(processor._actions), 1)
        self.assertIsNone(loop.tt_rtc_failure_reason)
        self.assertIn('pose changed', loop._action_policy_switch_error)

    def test_active_insertion_failure_still_stops_command_generation(self):
        from main_runtime.insertion_loop import tick

        processor = FakeProcessor(actions=[np.zeros(16)])
        loop = self._make_loop(processor, FakeRobot())
        loop._native_insertion = SimpleNamespace(
            active=True, tick=Mock(side_effect=RuntimeError('stale executed feedback')),
            stop=Mock(),
        )
        self.assertTrue(tick(loop))
        self.assertFalse(loop._running)
        self.assertEqual(processor.clear_count, 1)
        self.assertIn('stale executed feedback', loop.tt_rtc_failure_reason)

    def test_dry_run_publishes_preview_without_robot_command(self) -> None:
        action = np.asarray([0.1, 0.2], dtype=np.float64)
        processor = FakeProcessor(actions=[action])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)

        loop.set_publish_to_robot(False)
        loop.tick()

        self.assertEqual(len(robot.commands), 0)
        self.assertEqual(len(robot.previews), 1)
        np.testing.assert_allclose(robot.previews[0][0], action)

    def test_robot_mode_publishes_preview_and_robot_command(self) -> None:
        action = np.asarray([0.3, 0.4], dtype=np.float64)
        processor = FakeProcessor(actions=[action])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True

        loop.tick()

        self.assertEqual(len(robot.commands), 1)
        self.assertEqual(len(robot.previews), 1)
        np.testing.assert_allclose(robot.commands[0][0], action)
        np.testing.assert_allclose(robot.previews[0][0], action)

    def test_initial_vla_inference_latches_right_gripper_at_point_95(self) -> None:
        threshold_action = np.zeros(16, dtype=np.float64)
        threshold_action[15] = 0.7
        following_action = np.zeros(16, dtype=np.float64)
        following_action[15] = 0.1
        processor = FakeProcessor(actions=[threshold_action, following_action])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True

        loop.tick()
        loop.tick()

        self.assertTrue(loop._vla_right_gripper_hold_active)
        np.testing.assert_allclose(
            [command[0][15] for command in robot.commands],
            [0.95, 0.95],
        )
        np.testing.assert_allclose(
            [preview[0][15] for preview in robot.previews],
            [0.95, 0.95],
        )

    def test_rlt_inference_does_not_force_right_gripper_to_point_95(self) -> None:
        action = np.zeros(16, dtype=np.float64)
        action[15] = 0.7
        processor = FakeProcessor(actions=[action])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._active_action_policy_mode = "rlt"
        loop._active_rlt_robot_override = True

        loop.tick()

        self.assertFalse(loop._vla_right_gripper_hold_active)
        self.assertEqual(robot.commands[0][0][15], 0.7)

    def test_rlt_trace_records_the_final_command_passed_to_robot(self) -> None:
        class Trace:
            def __init__(self):
                self.events = []

            def submit(self, metadata, arrays=None, recording_id=None):
                self.events.append((metadata, arrays, recording_id))

        action = np.asarray([0.3, 0.4], dtype=np.float64)
        processor = FakeProcessor(actions=[action])
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._active_action_policy_mode = "rlt"
        loop._active_rlt_robot_override = True
        loop._rlt_trace = Trace()

        loop.tick()

        metadata, arrays, _recording_id = loop._rlt_trace.events[0]
        self.assertEqual(metadata["event"], "action_commanded")
        self.assertTrue(metadata["publish_success"])
        self.assertEqual(metadata["action_policy_mode"], "rlt")
        np.testing.assert_array_equal(arrays["commanded_action"], action[None])

    def test_robot_publish_error_does_not_crash_tick(self) -> None:
        class FailingRobot(FakeRobot):
            def publish_action(self, action, action_keys) -> None:
                raise RuntimeError("publish failed")

        processor = FakeProcessor(actions=[np.asarray([0.5], dtype=np.float64)])
        robot = FailingRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True

        loop.tick()

        self.assertEqual(len(robot.previews), 1)

    def test_robot_mode_publishes_idle_when_action_buffer_is_empty(self) -> None:
        processor = FakeProcessor(actions=[], buffer_size=100)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._action_keys = ["mobile"]

        loop.tick()

        self.assertEqual(robot.idles, [["mobile"]])
        self.assertEqual(len(robot.commands), 0)
        self.assertEqual(len(robot.previews), 0)

    def test_dry_run_does_not_publish_idle_when_action_buffer_is_empty(self) -> None:
        processor = FakeProcessor(actions=[], buffer_size=100)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = False
        loop._action_keys = ["mobile"]

        loop.tick()

        self.assertEqual(robot.idles, [])

    def test_mode_change_clears_buffer(self) -> None:
        processor = FakeProcessor()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)

        loop.set_publish_to_robot(True)

        self.assertEqual(processor.clear_count, 1)

    def test_pause_clears_buffer(self) -> None:
        processor = FakeProcessor()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)

        loop.pause()

        self.assertEqual(processor.clear_count, 1)

    def test_pause_rearms_pose_sync_and_stream_handoff(self) -> None:
        processor = FakeProcessor()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._initial_pose_sync_enabled = True
        loop._initial_pose_sync_completed = True

        loop.pause()

        self.assertFalse(loop._initial_pose_sync_completed)
        self.assertTrue(loop._stream_handoff_pending)

    def test_first_stream_chunk_is_prefixed_with_feedback_handoff(self) -> None:
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._stream_handoff_pending = True
        chunk = np.asarray([[1.0, 2.0], [3.0, 4.0]])

        combined, duration = loop._prepend_policy_handoff_locked(chunk)

        np.testing.assert_allclose(combined, [
            [0.0, 0.0],
            [1.0, 2.0],
            [3.0, 4.0],
        ])
        self.assertEqual(duration, 0.5)
        self.assertFalse(loop._stream_handoff_pending)

    def test_initial_pose_sync_discards_first_chunk_and_uses_effective_duration(self):
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=2,
            action_dim=2,
            action_list=[0.1, 0.2, 0.3, 0.4],
        )
        requester = FakeRequester(response)
        processor = FakeProcessor(buffer_size=3)
        robot = FakeRobot()
        loop = ControlLoop(requester=requester)
        loop._robot = robot
        loop._processor = processor
        loop._action_keys = ["arm"]
        loop._publish_to_robot = True
        loop._initial_pose_sync_enabled = True
        loop._initial_pose_sync_min_duration_s = 2.0

        started_at = __import__("time").monotonic()
        duration = loop.start()

        self.assertEqual(duration, 8.0)
        self.assertEqual(processor.clear_count, 1)
        self.assertEqual(processor.pushed_chunks, [])
        self.assertEqual(len(robot.syncs), 1)
        np.testing.assert_allclose(robot.syncs[0][0], [0.1, 0.2])
        self.assertGreaterEqual(loop._initial_pose_sync_deadline, started_at + 8.0)
        self.assertTrue(loop._initial_pose_sync_in_progress)
        self.assertTrue(loop._running)

    def test_tt_rtc_initial_pose_request_keeps_bootstrap_pending(self):
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=1,
            action_dim=2,
            action_list=[0.1, 0.2],
        )
        requester = FakeRequester(response)
        loop = ControlLoop(requester=requester)
        loop._robot = FakeRobot()
        loop._processor = FakeProcessor(buffer_size=0)
        loop._action_keys = ["arm"]
        loop._publish_to_robot = True
        loop._initial_pose_sync_enabled = True
        loop._action_request_mode = "tt_rtc"
        loop._tt_rtc_action_dim = 2
        loop._tt_rtc_bootstrap_pending = True

        loop.start()

        request = requester.keyword_calls[0]
        self.assertEqual(request["action_request_mode"], "tt_rtc")
        self.assertEqual(request["rtc_delay_steps"], 0)
        self.assertEqual(request["rtc_prefix_action_list"], [])
        self.assertTrue(loop._tt_rtc_bootstrap_pending)

    def test_action_policy_switch_is_rejected_during_initial_pose_sync(self):
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._initial_pose_sync_in_progress = True
        loop._rlt_enabled = True

        success, message = loop.set_action_policy("rlt")

        self.assertFalse(success)
        self.assertIn("initial pose sync", message)

    def test_pause_during_sync_publishes_current_pose_hold(self):
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._initial_pose_sync_in_progress = True

        self.assertTrue(loop.pause())

        self.assertEqual(robot.holds, [(["arm"], 0.1)])
        self.assertFalse(loop.initial_pose_sync_hold_required())

    def test_sync_completion_requests_a_fresh_chunk(self):
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=1,
            action_dim=2,
            action_list=[0.1, 0.2],
        )
        requester = FakeRequester(response)
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = ControlLoop(requester=requester)
        loop._robot = robot
        loop._processor = processor
        loop._action_keys = ["arm"]
        loop._publish_to_robot = True
        loop._initial_pose_sync_enabled = True

        loop.start()
        loop._initial_pose_sync_deadline = 0.0
        loop.tick()
        loop._request_thread.join(timeout=1.0)

        self.assertEqual(len(requester.calls), 2)
        self.assertEqual(len(processor.pushed_chunks), 1)
        self.assertTrue(loop._initial_pose_sync_completed)
        self.assertFalse(loop._initial_pose_sync_in_progress)

    def test_deferred_sync_waits_for_second_start_without_new_policy_request(self):
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=1,
            action_dim=2,
            action_list=[0.1, 0.2],
        )
        requester = FakeRequester(response)
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = ControlLoop(requester=requester)
        loop._robot = robot
        loop._processor = processor
        loop._action_keys = ["arm"]
        loop._publish_to_robot = True
        loop._initial_pose_sync_enabled = True
        loop._initial_pose_sync_deferred_activation = True

        self.assertEqual(loop.start(), 8.0)
        self.assertIsNone(loop._initial_pose_sync_deadline)
        loop.tick()
        self.assertEqual(len(requester.calls), 1)
        self.assertIsNone(loop._request_thread)

        activated_at = __import__("time").monotonic()
        self.assertEqual(loop.start(), 8.0)

        self.assertEqual(len(requester.calls), 1)
        self.assertGreaterEqual(
            loop._initial_pose_sync_deadline,
            activated_at + 8.0,
        )

    def test_failed_sync_hold_remains_retryable(self):
        class FailingHoldRobot(FakeRobot):
            def publish_current_pose_hold(self, action_keys, duration_s=0.1):
                raise RuntimeError("joint state unavailable")

        processor = FakeProcessor(buffer_size=0)
        robot = FailingHoldRobot()
        loop = self._make_loop(processor, robot)
        loop._publish_to_robot = True
        loop._initial_pose_sync_in_progress = True

        self.assertFalse(loop.stop())
        self.assertTrue(loop.initial_pose_sync_hold_required())
        self.assertFalse(loop._running)

    def test_refill_threshold_includes_observed_request_latency(self) -> None:
        processor = FakeProcessor()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._refill_margin_s = 0.25
        loop._request_latency_ema_s = 0.25

        self.assertEqual(loop._refill_threshold(processor), 50)

    def test_initial_latency_sample_is_ignored_for_warmup(self) -> None:
        processor = FakeProcessor()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._latency_warmup_remaining = 1

        loop._record_request_latency(5.0)
        self.assertIsNone(loop._request_latency_ema_s)

        loop._record_request_latency(0.25)
        self.assertEqual(loop._request_latency_ema_s, 0.25)

    def test_refill_latency_outlier_is_ignored(self) -> None:
        processor = FakeProcessor()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._latency_warmup_remaining = 0
        loop._max_refill_latency_s = 1.0

        loop._record_request_latency(0.2)
        loop._record_request_latency(5.0)

        self.assertEqual(loop._request_latency_ema_s, 0.2)

    def test_async_mode_requests_before_buffer_is_empty(self) -> None:
        processor = FakeProcessor(buffer_size=10)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._action_request_mode = "async"
        loop._refill_margin_s = 0.2
        loop._request_latency_ema_s = None

        self.assertTrue(loop._should_request_actions(processor))

        processor.buffer_size = 30
        self.assertFalse(loop._should_request_actions(processor))

    def test_sync_mode_waits_until_buffer_is_empty(self) -> None:
        processor = FakeProcessor(buffer_size=1)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._action_request_mode = "sync"

        self.assertFalse(loop._should_request_actions(processor))

        processor.buffer_size = 0
        self.assertTrue(loop._should_request_actions(processor))

    def test_tt_rtc_reuses_latency_estimate_capped_at_six_source_steps(self) -> None:
        processor = FakeProcessor(buffer_size=4)
        loop = self._make_loop(processor, FakeRobot())
        loop._action_request_mode = "tt_rtc"
        loop._refill_margin_s = 0.2
        loop._request_latency_ema_s = 0.05
        self.assertTrue(loop._should_request_actions(processor))
        processor.buffer_size = 5
        self.assertFalse(loop._should_request_actions(processor))
        loop._request_latency_ema_s = 0.55
        processor.buffer_size = 6
        self.assertTrue(loop._should_request_actions(processor))
        processor.buffer_size = 7
        self.assertFalse(loop._should_request_actions(processor))
        loop._latency_warmup_remaining = 0
        loop._record_request_latency(2.5)
        self.assertAlmostEqual(loop._request_latency_ema_s, 0.2 * 2.5 + 0.8 * 0.55)

    def test_tt_rtc_drained_timeline_sends_idle_while_request_is_pending(self) -> None:
        processor = TTActionTimeline()
        processor.push_actions(np.ones((6, 19)))
        for _ in range(60):
            processor.pop_action()
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._action_request_mode = "tt_rtc"
        loop._publish_to_robot = True
        loop._request_thread = SimpleNamespace(is_alive=lambda: True)
        loop.tick()
        self.assertEqual(robot.commands, [])
        self.assertEqual(len(robot.idles), 1)
        self.assertTrue(loop._running)

    def test_tt_rtc_requests_at_six_source_actions_or_bootstrap(self) -> None:
        processor = FakeProcessor(buffer_size=7)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._action_request_mode = "tt_rtc"

        self.assertFalse(loop._should_request_actions(processor))
        processor.buffer_size = 6
        self.assertTrue(loop._should_request_actions(processor))
        processor.buffer_size = 0
        self.assertTrue(loop._should_request_actions(processor))

    def test_sync_mode_buffers_chunk_without_scheduled_skip(self) -> None:
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=2,
            action_dim=2,
            action_list=[0.1, 0.2, 0.3, 0.4],
        )
        processor = FakeProcessor(buffer_size=0)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer("pick", loop._generation, "sync")

        self.assertEqual(len(processor.pushed_chunks), 1)
        self.assertIsNone(processor.scheduled_delays[-1])
        self.assertEqual(processor.align_flags[-1], False)

    def test_tt_rtc_configures_15_hz_source_with_100_hz_output(self) -> None:
        loop = ControlLoop(
            requester=object(),
            inference_hz=30.0,
            control_hz=100.0,
            postprocess_actions=True,
        )

        with patch(
            "main_runtime.control_loop.RobotClient",
            side_effect=lambda *_args, **_kwargs: FakeRobot(),
        ):
            loop.configure(
                robot_type="ffw_sg2_rev1",
                action_request_mode="tt_rtc",
            )

        self.assertEqual(loop._processor.output_hz, 100.0)
        source = np.arange(16, dtype=np.float64).reshape(16, 1)
        loop._processor.push_actions(source)
        self.assertEqual(loop._processor.buffer_size, 16)
        self.assertAlmostEqual(loop._tick_period(), 0.01)

        outputs = [loop._processor.pop_action() for _ in range(61)]
        self.assertEqual(loop._processor.buffer_size, 6)
        np.testing.assert_allclose(loop._processor.peek_actions(), source[10:])
        np.testing.assert_allclose(outputs[0], source[0])
        np.testing.assert_allclose(outputs[-1], source[9])

        remaining_outputs = [loop._processor.pop_action() for _ in range(40)]
        self.assertEqual(loop._processor.buffer_size, 0)
        np.testing.assert_allclose(remaining_outputs[-1], source[-1])
        loop.deconfigure()

    def test_tt_rtc_uses_requested_control_rate_without_changing_source_clock(self):
        for hz in (50.0, 100.0, 200.0):
            with self.subTest(control_hz=hz), patch(
                "main_runtime.control_loop.RobotClient", return_value=FakeRobot()
            ):
                loop = ControlLoop(requester=object(), control_hz=100.0)
                loop.configure(robot_type="f2", action_request_mode="tt_rtc",
                               tt_rtc_horizon=32, tt_rtc_action_dim=16,
                               control_hz=hz)
                self.assertEqual(loop._processor.output_hz, hz)
                self.assertAlmostEqual(loop._tick_period(), 1.0 / hz)
                source = np.arange(32, dtype=np.float64).reshape(32, 1)
                loop._processor.push_actions(source)
                # At 0.4 seconds the same six source actions have been used,
                # independently of how many interpolated commands were sent.
                for _ in range(round(0.4 * hz) + 1):
                    loop._processor.pop_action()
                np.testing.assert_allclose(loop._processor.peek_actions(), source[7:])
                loop.deconfigure()

    def test_tt_rtc_refill_request_carries_six_action_prefix(self) -> None:
        prefix = np.arange(6 * 19, dtype=np.float64).reshape(6, 19)
        postfix = 1000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        response_chunk = np.concatenate((prefix, postfix), axis=0)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=response_chunk.reshape(-1).tolist(),
        )
        requester = FakeRequester(response)
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)
        loop = ControlLoop(requester=requester)
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "base",
            prefix.copy(),
        )

        self.assertEqual(processor.buffer_size, 16)
        np.testing.assert_allclose(
            processor.peek_actions(),
            np.concatenate((prefix, postfix), axis=0),
        )
        request_fields = requester.keyword_calls[-1]
        self.assertEqual(request_fields["action_request_mode"], "tt_rtc")
        self.assertEqual(request_fields["rtc_delay_steps"], 6)
        self.assertEqual(request_fields["rtc_action_dim"], 19)
        self.assertEqual(
            request_fields["rtc_prefix_action_list"],
            prefix.reshape(-1).tolist(),
        )

    def test_tt_rtc_tick_bootstraps_empty_queue_after_load_sync_and_clear(self):
        for horizon, dimension in ((16, 19), (32, 16)):
            for sync in (False, True):
                with self.subTest(shape=(horizon, dimension), initial_pose_sync=sync):
                    source = np.full((horizon, dimension), 0.25)
                    requester = FakeRequester(SimpleNamespace(
                        success=True, message="ok", chunk_size=horizon,
                        action_dim=dimension, action_list=source.reshape(-1).tolist(),
                    ))
                    robot = FakeRobot()
                    loop = ControlLoop(requester=requester)
                    with patch("main_runtime.control_loop.RobotClient", return_value=robot), patch(
                        "main_runtime.control_loop.create_rlt_trace_publisher", return_value=None,
                    ):
                        loop.configure("f2", action_keys=["arm_left", "arm_right"],
                                       publish_to_robot=sync, action_request_mode="tt_rtc",
                                       rlt_enabled=True, tt_rtc_horizon=horizon,
                                       tt_rtc_action_dim=dimension, initial_pose_sync=sync)
                    for restart in (False, True):
                        if restart:
                            loop.pause()
                        self.assertEqual(loop._processor.peek_actions().shape, (0, 0))
                        loop.start()
                        if sync:
                            self.assertTrue(loop._initial_pose_sync_in_progress)
                            loop._initial_pose_sync_deadline = time.monotonic() - 0.01
                        loop.tick()
                        self.assertIsNotNone(loop._request_thread)
                        loop._request_thread.join(timeout=1.0)
                        self.assertFalse(loop._request_thread.is_alive())
                        self.assertIsNone(loop.tt_rtc_failure_reason)
                        self.assertTrue(loop._running)
                        self.assertFalse(loop._tt_rtc_bootstrap_pending)
                        self.assertGreaterEqual(loop._processor.buffer_size, horizon)
                        fields = requester.keyword_calls[-1]
                        self.assertEqual(fields["rtc_delay_steps"], 0)
                        self.assertEqual(fields["rtc_action_dim"], dimension)
                        self.assertEqual(fields["rtc_prefix_action_list"], [])
                        loop.tick()
                        self.assertTrue(robot.previews)
                        if sync:
                            self.assertTrue(robot.commands)
                    loop.deconfigure()

    def test_empty_bootstrap_queue_does_not_accept_a_wrong_nonzero_width(self):
        prefix = np.empty((0, 16))
        with self.assertRaisesRegex(ValueError, "captured action_dim"):
            ControlLoop._validate_tt_rtc_captured_queue(
                prefix, np.empty((0, 19)), action_dim=16, action_horizon=32,
            )
        with self.assertRaisesRegex(ValueError, "captured action_dim"):
            ControlLoop._validate_tt_rtc_captured_queue(
                prefix, np.empty((1, 0)), action_dim=16, action_horizon=32,
            )

    def test_tt_rtc_32x16_bootstrap_and_refill_keep_single_prefix(self):
        source = np.arange(32 * 16, dtype=np.float64).reshape(32, 16)
        response = SimpleNamespace(success=True, message="ok", chunk_size=32,
                                   action_dim=16, action_list=source.reshape(-1).tolist())
        requester = FakeRequester(response)
        loop = ControlLoop(requester=requester)
        with patch("main_runtime.control_loop.RobotClient", return_value=FakeRobot()):
            loop.configure("f2", action_keys=["arm_left", "arm_right"],
                           action_request_mode="tt_rtc", tt_rtc_horizon=32,
                           tt_rtc_action_dim=16)
        loop._running = True
        loop._request_and_buffer("drill", loop._generation, "tt_rtc", "base")
        self.assertEqual(requester.keyword_calls[-1]["rtc_action_dim"], 16)
        self.assertEqual(requester.keyword_calls[-1]["rtc_delay_steps"], 0)
        np.testing.assert_array_equal(loop._processor.peek_actions(), source)
        for _ in range(300):
            if loop._processor.buffer_size <= 6:
                break
            loop._processor.pop_action()
        prefix = loop._processor.peek_actions()
        self.assertEqual(prefix.shape, (6, 16))
        postfix = 1000 + np.arange(26 * 16, dtype=np.float64).reshape(26, 16)
        response.action_list = np.concatenate((prefix, postfix)).reshape(-1).tolist()
        loop._request_and_buffer("drill", loop._generation, "tt_rtc", "base", prefix)
        self.assertEqual(requester.keyword_calls[-1]["rtc_delay_steps"], 6)
        self.assertEqual(requester.keyword_calls[-1]["rtc_prefix_action_list"], prefix.reshape(-1).tolist())
        np.testing.assert_array_equal(loop._processor.peek_actions(), np.concatenate((prefix, postfix)))

    def test_tt_rtc_dual_rate_refill_appends_only_new_postfix(self) -> None:
        source = np.repeat(
            np.arange(16, dtype=np.float64).reshape(16, 1),
            19,
            axis=1,
        )
        postfix = np.repeat(
            np.arange(16, 26, dtype=np.float64).reshape(10, 1),
            19,
            axis=1,
        )
        processor = TTActionTimeline(source_hz=15.0, control_hz=100.0)
        processor.push_actions(source)
        for _ in range(61):
            processor.pop_action()
        prefix = processor.peek_actions()
        self.assertEqual(prefix.shape, (6, 19))

        response_chunk = np.concatenate((prefix, postfix), axis=0)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=response_chunk.reshape(-1).tolist(),
        )
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "base",
            prefix.copy(),
        )

        self.assertEqual(processor.buffer_size, 16)
        np.testing.assert_allclose(
            processor.peek_actions(),
            np.concatenate((prefix, postfix), axis=0),
        )

    def test_tt_rtc_rlt_appends_complete_ten_action_postfix(self) -> None:
        prefix = np.arange(6 * 19, dtype=np.float64).reshape(6, 19)
        rlt_chunk = 2000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        reference = 3000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=10,
            action_dim=19,
            action_list=rlt_chunk.reshape(-1).tolist(),
            rtc_reference_chunk_size=10,
            rtc_reference_action_list=reference.reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "rlt",
            prefix.copy(),
        )

        np.testing.assert_allclose(
            processor.peek_actions(),
            np.concatenate((prefix, rlt_chunk), axis=0),
        )

    def test_tt_rtc_switches_vla_and_mlp_without_draining_prefix(self) -> None:
        for active_mode, target_mode in (("base", "rlt"), ("rlt", "base")):
            with self.subTest(active=active_mode, target=target_mode):
                source = np.arange(7 * 19, dtype=np.float64).reshape(7, 19)
                source[:, 15] = 0.5
                prefix = source[1:]
                postfix = (
                    4000.0
                    + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
                )
                reference = (
                    8000.0
                    + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
                )
                request_prefix = prefix.copy()
                response_chunk = (
                    np.concatenate((request_prefix, postfix), axis=0)
                    if target_mode == "base"
                    else postfix
                )
                response = SimpleNamespace(
                    success=True,
                    message="ok",
                    chunk_size=len(response_chunk),
                    action_dim=19,
                    action_list=response_chunk.reshape(-1).tolist(),
                    rtc_reference_chunk_size=(
                        10 if target_mode == "rlt" else 0
                    ),
                    rtc_reference_action_list=(
                        reference.reshape(-1).tolist()
                        if target_mode == "rlt"
                        else []
                    ),
                )
                requester = FakeRequester(response)
                processor = TTActionTimeline(source_hz=15.0, control_hz=100.0)
                processor.push_actions(source)
                robot = FakeRobot()
                loop = self._make_loop(processor, robot)
                loop._requester = requester
                loop._action_request_mode = "tt_rtc"
                loop._rlt_enabled = True
                loop._active_action_policy_mode = active_mode
                if active_mode == "rlt":
                    loop._tt_rtc_rlt_vla_reference = reference.copy()
                result = []

                switch_thread = threading.Thread(
                    target=lambda: result.append(
                        loop.set_action_policy(target_mode, timeout_s=1.0)
                    )
                )
                switch_thread.start()
                for _ in range(100):
                    if loop._pending_action_policy_mode == target_mode:
                        break
                    threading.Event().wait(0.001)

                loop.tick()
                loop._request_thread.join(timeout=1.0)
                switch_thread.join(timeout=1.0)

                self.assertFalse(switch_thread.is_alive())
                self.assertEqual(result, [
                    (True, f"{target_mode.upper()} action active")
                ])
                self.assertEqual(loop._active_action_policy_mode, target_mode)
                self.assertIsNone(loop._pending_action_policy_mode)
                self.assertEqual(requester.calls[-1], ("", target_mode))
                np.testing.assert_allclose(
                    processor.peek_actions(),
                    np.concatenate((prefix, postfix), axis=0),
                )
                self.assertEqual(len(robot.previews), 1)
                self.assertEqual(robot.idles, [])

    def test_tt_rtc_32x16_configures_rlt_and_switches_both_routes(self):
        for active, target in (("base", "rlt"), ("rlt", "base")):
            with self.subTest(active=active, target=target):
                source = np.arange(7 * 16, dtype=np.float64).reshape(7, 16)
                source[:, 15] = 0.5
                prefix = source[1:].copy()
                reference = 8000. + np.arange(10 * 16).reshape(10, 16)
                request_prefix = prefix.copy()
                length = 26 if target == "base" else 10
                postfix = 4000. + np.arange(length * 16).reshape(length, 16)
                chunk = np.concatenate((request_prefix, postfix)) if target == "base" else postfix
                requester = FakeRequester(SimpleNamespace(
                    success=True, message="ok", chunk_size=len(chunk), action_dim=16,
                    action_list=chunk.reshape(-1).tolist(),
                    rtc_reference_chunk_size=(10 if target == "rlt" else 0),
                    rtc_reference_action_list=(reference.reshape(-1).tolist() if target == "rlt" else []),
                ))
                robot = FakeRobot()
                loop = ControlLoop(requester=requester)
                with patch("main_runtime.control_loop.RobotClient", return_value=robot), patch(
                    "main_runtime.control_loop.create_rlt_trace_publisher", return_value=None,
                ):
                    loop.configure("f2", action_keys=["arm_left", "arm_right"],
                                   action_request_mode="tt_rtc", rlt_enabled=True,
                                   tt_rtc_horizon=32, tt_rtc_action_dim=16)
                loop.start(publish_to_robot=False)
                loop._processor.push_actions(source)
                loop._active_action_policy_mode = active
                if active == "rlt":
                    loop._tt_rtc_rlt_vla_reference = reference.copy()
                results = []
                worker = threading.Thread(target=lambda: results.append(
                    loop.set_action_policy(target, timeout_s=1.0)))
                worker.start()
                for _ in range(100):
                    if loop._pending_action_policy_mode == target:
                        break
                    threading.Event().wait(0.001)
                loop.tick()
                loop._request_thread.join(timeout=1.0)
                worker.join(timeout=1.0)
                self.assertEqual(results, [(True, f"{target.upper()} action active")])
                self.assertEqual(loop._active_action_policy_mode, target)
                self.assertEqual(requester.keyword_calls[-1]["rtc_action_dim"], 16)
                self.assertEqual(requester.keyword_calls[-1]["rtc_delay_steps"], 6)
                np.testing.assert_array_equal(loop._processor.peek_actions(), np.concatenate((prefix, postfix)))
                self.assertEqual(robot.commands, [])
                loop.deconfigure()

    def test_tt_rtc_mlp_to_vla_holds_closed_right_gripper_at_point_95(
        self,
    ) -> None:
        prefix = np.zeros((6, 16), dtype=np.float64)
        prefix[:, 15] = 0.7
        first_postfix = np.ones((10, 16), dtype=np.float64) * 0.2
        processor = TTActionTimeline(source_hz=15.0, control_hz=100.0)
        processor.push_actions(prefix)
        loop = ControlLoop(requester=object())
        loop._running = True
        loop._processor = processor
        loop._tt_rtc_horizon = 16
        loop._tt_rtc_action_dim = 16
        loop._active_action_policy_mode = "rlt"
        loop._pending_action_policy_mode = "base"

        committed, reason = loop._commit_tt_rtc_chunk_locked(
            chunk=np.concatenate((prefix, first_postfix), axis=0),
            captured_prefix=prefix,
            captured_actions=prefix,
            delay_steps=len(prefix),
            prefix_captured_at=time.monotonic(),
            action_policy_mode="base",
        )

        self.assertTrue(committed, reason)
        np.testing.assert_allclose(processor.peek_actions()[:6, 15], 0.7)
        np.testing.assert_allclose(processor.peek_actions()[6:, 15], 0.95)
        self.assertTrue(loop._vla_right_gripper_hold_active)

        while processor.peek_actions().shape[0]:
            processor.pop_action()
        next_postfix = np.ones((16, 16), dtype=np.float64) * 0.1
        committed, reason = loop._commit_tt_rtc_chunk_locked(
            chunk=next_postfix,
            captured_prefix=np.empty((0, 16), dtype=np.float64),
            captured_actions=np.empty((0, 16), dtype=np.float64),
            delay_steps=0,
            prefix_captured_at=time.monotonic(),
            action_policy_mode="base",
        )

        self.assertTrue(committed, reason)
        np.testing.assert_allclose(processor.peek_actions()[:, 15], 0.95)

    def test_tt_rtc_mlp_to_vla_does_not_hold_open_right_gripper(self) -> None:
        prefix = np.zeros((6, 16), dtype=np.float64)
        prefix[:, 15] = 0.69
        postfix = np.ones((10, 16), dtype=np.float64) * 0.2
        processor = TTActionTimeline(source_hz=15.0, control_hz=100.0)
        processor.push_actions(prefix)
        loop = ControlLoop(requester=object())
        loop._running = True
        loop._processor = processor
        loop._tt_rtc_horizon = 16
        loop._tt_rtc_action_dim = 16
        loop._active_action_policy_mode = "rlt"
        loop._pending_action_policy_mode = "base"

        committed, reason = loop._commit_tt_rtc_chunk_locked(
            chunk=np.concatenate((prefix, postfix), axis=0),
            captured_prefix=prefix,
            captured_actions=prefix,
            delay_steps=len(prefix),
            prefix_captured_at=time.monotonic(),
            action_policy_mode="base",
        )

        self.assertTrue(committed, reason)
        np.testing.assert_allclose(processor.peek_actions()[6:, 15], 0.2)
        self.assertFalse(loop._vla_right_gripper_hold_active)

    def test_tt_rtc_repeated_dual_rate_refills_preserve_each_action(self) -> None:
        # Exercise both wire formats, startup, and route changes against the
        # actual interpolating timeline. Model/transport latency uses a fake
        # clock; no robot, GPU, or wall-clock sleeps are involved.
        routes = (("base",) * 4, ("rlt",) * 4, ("base", "rlt", "base", "rlt"))
        for modes in routes:
            for latency_ticks in (0, 20, 35, 55, 120):
                with self.subTest(modes=modes, latency_ticks=latency_ticks):
                    processor = TTActionTimeline(source_hz=15.0, control_hz=100.0)
                    loop = self._make_loop(processor, FakeRobot())
                    loop._action_request_mode = "tt_rtc"
                    loop._rlt_enabled = True
                    loop._tt_rtc_rlt_response_timeout_s = 2.0  # Timeline test includes 1.2s requests.
                    now = [100.0]
                    outputs = []
                    next_waypoint = 0

                    def control_tick():
                        outputs.append(processor.pop_action())
                        now[0] += 0.01

                    for request_index, mode in enumerate(modes):
                        if request_index:
                            for _ in range(120):
                                if loop._should_request_actions(processor):
                                    break
                                control_tick()
                        prefix = processor.peek_actions()
                        delay = len(prefix)
                        if request_index == 0:
                            self.assertEqual(delay, 0)
                        else:
                            self.assertGreaterEqual(delay, 1)
                            self.assertLessEqual(delay, 6)
                        fresh_count = 16 - delay if mode == "base" else 10
                        fresh = np.repeat(
                            np.arange(
                                next_waypoint, next_waypoint + fresh_count,
                                dtype=np.float64,
                            )[:, None], 19, axis=1,
                        )
                        next_waypoint += fresh_count
                        chunk = (
                            np.concatenate((prefix, fresh))
                            if delay and mode == "base" else fresh
                        )
                        response = SimpleNamespace(
                            success=True, message="ok", chunk_size=len(chunk),
                            action_dim=19, action_list=chunk.reshape(-1).tolist(),
                            rtc_reference_chunk_size=(10 if mode == "rlt" else 0),
                            rtc_reference_action_list=(
                                fresh.reshape(-1).tolist()
                                if mode == "rlt"
                                else []
                            ),
                        )

                        class DelayedRequester(FakeRequester):
                            def get_action(self, *args, **kwargs):
                                if delay:
                                    for _ in range(latency_ticks):
                                        control_tick()
                                return super().get_action(*args, **kwargs)

                        loop._requester = DelayedRequester(response)
                        loop._pending_action_policy_mode = mode
                        with patch(
                            "main_runtime.control_loop.time.monotonic",
                            side_effect=lambda: now[0],
                        ):
                            loop._request_and_buffer(
                                "pick", loop._generation, "tt_rtc", mode, prefix,
                            )
                        self.assertIsNone(loop.tt_rtc_failure_reason)
                        self.assertEqual(loop._active_action_policy_mode, mode)
                        self.assertEqual(
                            loop._requester.keyword_calls[-1]["rtc_delay_steps"], delay,
                        )
                        np.testing.assert_array_equal(
                            processor.peek_actions()[-fresh_count:], fresh,
                        )

                    # A ramp makes duplicates, skipped waypoints, and phase
                    # resets visible across every VLA/MLP chunk boundary.
                    for _ in range(60):
                        control_tick()
                    if latency_ticks <= 35:
                        np.testing.assert_allclose(
                            np.asarray(outputs)[:, 0], np.arange(len(outputs)) * 0.15,
                            rtol=0.0, atol=1e-12,
                        )
                    else:
                        self.assertTrue(any(action is None for action in outputs))
                        values = np.asarray([a for a in outputs if a is not None])[:, 0]
                        self.assertTrue(np.all(np.diff(values) >= -1e-12))
                        self.assertTrue(np.all(np.diff(values) <= 0.15 + 1e-12))

    def test_tt_rtc_switch_during_inflight_request_uses_old_postfix_as_bridge(
        self,
    ) -> None:
        initial_prefix = np.arange(6 * 19, dtype=np.float64).reshape(6, 19)
        old_postfix = (
            6000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        )
        target_postfix = (
            7000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        )
        old_response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=np.concatenate(
                (initial_prefix, old_postfix), axis=0
            ).reshape(-1).tolist(),
        )
        target_response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=10,
            action_dim=19,
            action_list=target_postfix.reshape(-1).tolist(),
            rtc_reference_chunk_size=10,
            rtc_reference_action_list=(target_postfix + 1000.0).reshape(-1).tolist(),
        )
        request_started = threading.Event()
        release_old_response = threading.Event()

        class BlockingRequester:
            def get_action(self, _task_instruction, action_policy_mode, **_kwargs):
                if action_policy_mode == "base":
                    request_started.set()
                    release_old_response.wait(timeout=1.0)
                    return old_response
                return target_response

        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(initial_prefix)
        loop = ControlLoop(requester=BlockingRequester())
        loop._running = True
        loop._processor = processor
        loop._action_request_mode = "tt_rtc"
        loop._rlt_enabled = True
        generation = loop._generation
        old_thread = threading.Thread(
            target=lambda: loop._request_and_buffer(
                "pick",
                generation,
                "tt_rtc",
                "base",
                initial_prefix.copy(),
            )
        )
        loop._request_thread = old_thread
        old_thread.start()
        self.assertTrue(request_started.wait(timeout=1.0))
        switch_result = []
        switch_thread = threading.Thread(
            target=lambda: switch_result.append(
                loop.set_action_policy("rlt", timeout_s=1.0)
            )
        )
        switch_thread.start()
        for _ in range(100):
            if loop._pending_action_policy_mode == "rlt":
                break
            threading.Event().wait(0.001)

        self.assertEqual(loop._generation, generation)
        release_old_response.set()
        old_thread.join(timeout=1.0)

        self.assertEqual(loop._active_action_policy_mode, "base")
        self.assertEqual(loop._pending_action_policy_mode, "rlt")
        self.assertEqual(processor.buffer_size, 16)
        for _ in range(10):
            self.assertIsNotNone(processor.pop_action())
        target_prefix = processor.peek_actions()
        self.assertEqual(target_prefix.shape, (6, 19))

        loop._request_and_buffer(
            "pick",
            generation,
            "tt_rtc",
            "rlt",
            target_prefix,
        )
        switch_thread.join(timeout=1.0)

        self.assertEqual(switch_result, [(True, "RLT action active")])
        self.assertEqual(loop._active_action_policy_mode, "rlt")
        self.assertEqual(processor.buffer_size, 16)
        np.testing.assert_allclose(
            processor.peek_actions(),
            np.concatenate((target_prefix, target_postfix), axis=0),
        )

    def test_tt_rtc_rejected_mlp_postfix_latches_safe_pause(
        self,
    ) -> None:
        prefix = np.arange(6 * 19, dtype=np.float64).reshape(6, 19)
        invalid_chunk = np.zeros((9, 19), dtype=np.float64)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=9,
            action_dim=19,
            action_list=invalid_chunk.reshape(-1).tolist(),
            rtc_reference_chunk_size=10,
            rtc_reference_action_list=np.zeros((10, 19)).reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor
        loop._rlt_enabled = True
        loop._active_action_policy_mode = "rlt"
        generation = loop._generation

        loop._request_and_buffer(
            "pick",
            generation,
            "tt_rtc",
            "rlt",
            prefix.copy(),
        )

        self.assertEqual(loop._active_action_policy_mode, "base")
        self.assertIsNone(loop._pending_action_policy_mode)
        self.assertEqual(loop._generation, generation + 1)
        self.assertFalse(loop._running)
        self.assertEqual(processor.buffer_size, 0)
        self.assertIn("MLP response rejected", loop.tt_rtc_failure_reason)

    def test_tt_rtc_failed_mlp_handoff_reports_failure_and_latches_pause(
        self,
    ) -> None:
        source = np.arange(7 * 19, dtype=np.float64).reshape(7, 19)
        invalid_chunk = np.zeros((9, 19), dtype=np.float64)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=9,
            action_dim=19,
            action_list=invalid_chunk.reshape(-1).tolist(),
            rtc_reference_chunk_size=10,
            rtc_reference_action_list=np.zeros((10, 19)).reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(source)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._requester = FakeRequester(response)
        loop._action_request_mode = "tt_rtc"
        loop._rlt_enabled = True
        result = []
        switch_thread = threading.Thread(
            target=lambda: result.append(
                loop.set_action_policy("rlt", timeout_s=1.0)
            )
        )
        switch_thread.start()
        for _ in range(100):
            if loop._pending_action_policy_mode == "rlt":
                break
            threading.Event().wait(0.001)

        loop.tick()
        loop._request_thread.join(timeout=1.0)
        switch_thread.join(timeout=1.0)

        self.assertFalse(switch_thread.is_alive())
        self.assertEqual(loop._active_action_policy_mode, "base")
        self.assertEqual(len(result), 1)
        self.assertFalse(result[0][0])
        self.assertIn("MLP response rejected", result[0][1])
        self.assertFalse(loop._running)
        self.assertEqual(processor.buffer_size, 0)
        self.assertEqual(len(robot.previews), 1)
        self.assertEqual(robot.idles, [])

    def test_tt_rtc_accepts_consumed_suffix_of_captured_prefix(self) -> None:
        prefix = np.arange(6 * 19, dtype=np.float64).reshape(6, 19)
        postfix = 3000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        response_chunk = np.concatenate((prefix, postfix), axis=0)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=response_chunk.reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)

        class ConsumingRequester(FakeRequester):
            def get_action(self, *args, **kwargs):
                processor.pop_action()
                processor.pop_action()
                return super().get_action(*args, **kwargs)

        loop = ControlLoop(requester=ConsumingRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "base",
            prefix.copy(),
        )

        np.testing.assert_allclose(
            processor.peek_actions(),
            np.concatenate((prefix[2:], postfix), axis=0),
        )

    def test_tt_rtc_accepts_response_after_prefix_window(self) -> None:
        prefix = np.zeros((6, 19), dtype=np.float64)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=np.zeros((16, 19), dtype=np.float64).reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        with patch(
            "main_runtime.control_loop.time.monotonic",
            side_effect=[100.300, 100.310, 100.310, 100.410],
        ):
            loop._request_and_buffer(
                "pick",
                loop._generation,
                "tt_rtc",
                "base",
                prefix.copy(),
                100.0,
            )

        self.assertEqual(processor.buffer_size, 16)
        self.assertTrue(loop._running)
        self.assertIsNone(loop.tt_rtc_failure_reason)

    def test_tt_rtc_passes_remaining_normal_timeout_to_requester(self) -> None:
        prefix = np.zeros((6, 19), dtype=np.float64)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=np.zeros((16, 19), dtype=np.float64).reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)
        requester = FakeRequester(response)
        loop = ControlLoop(requester=requester)
        loop._running = True
        loop._processor = processor

        with patch("main_runtime.control_loop.time.monotonic", return_value=10.1):
            loop._request_and_buffer(
                "pick",
                loop._generation,
                "tt_rtc",
                "base",
                prefix.copy(),
                10.0,
            )

        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 4.9)
        self.assertTrue(loop._running)
        self.assertEqual(processor.buffer_size, 16)

    def _rlt_robot_deadline_loop(self, action_dim=16, horizon=32):
        # No SDK or ROS objects: all robot output is captured by FakeRobot.
        prefix = np.zeros((6, action_dim), dtype=np.float64)
        response = SimpleNamespace(
            success=True, message="ok", chunk_size=10, action_dim=action_dim,
            action_list=np.ones((10, action_dim)).reshape(-1).tolist(),
            rtc_reference_chunk_size=10,
            rtc_reference_action_list=np.ones((10, action_dim)).reshape(-1).tolist(),
        )
        requester = FakeRequester(response)
        loop = self._make_loop(TTActionTimeline(), FakeRobot())
        loop._requester = requester
        loop._publish_to_robot = True
        loop._action_request_mode = "tt_rtc"
        loop._active_action_policy_mode = "rlt"
        loop._active_rlt_robot_override = True
        loop._tt_rtc_bootstrap_pending = False
        loop._tt_rtc_action_dim = action_dim
        loop._tt_rtc_horizon = horizon
        loop._processor.push_actions(prefix)
        loop._tt_rtc_rlt_vla_reference = np.zeros((10, action_dim))
        return loop, requester, prefix

    def test_tt_rtc_rlt_accepts_yesterday_latencies_in_both_routes(self):
        for dim, horizon in ((16, 32), (19, 16)):
            for publish in (False, True):
                for latency in (0.3, 0.401, 0.481, 0.623, 0.7, 0.721, 0.99, 1.2, 4.7, 4.99):
                    with self.subTest(dim=dim, publish=publish, latency=latency):
                        loop, requester, prefix = self._rlt_robot_deadline_loop(dim, horizon)
                        loop._publish_to_robot = publish
                        now = [100.0]
                        original = requester.get_action
                        def get_action(*args, **kwargs):
                            # Consume the entire prefix just as the real source
                            # timeline does during a long inference request.
                            while loop._processor.pop_action() is not None:
                                pass
                            now[0] = 100.0 + latency
                            return original(*args, **kwargs)
                        with patch("main_runtime.control_loop.time.monotonic", side_effect=lambda: now[0]), \
                                patch.object(requester, "get_action", side_effect=get_action):
                            loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt", prefix, 100.0)
                        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 5.0)
                        self.assertEqual(loop._processor.buffer_size, 10)
                        self.assertTrue(loop._running, loop.tt_rtc_failure_reason)
                        self.assertIsNone(loop.tt_rtc_failure_reason)
                        # No samples are skipped when resuming from a hold.
                        np.testing.assert_array_equal(loop._processor.peek_actions(), np.ones((10, dim)))
                        self.assertEqual(loop._robot.commands, [])

    def test_tt_rtc_rlt_rejects_response_beyond_five_seconds(self):
        loop, requester, prefix = self._rlt_robot_deadline_loop()
        now = [100.0]
        original = requester.get_action
        def get_action(*args, **kwargs):
            now[0] = 105.001
            return original(*args, **kwargs)
        with patch("main_runtime.control_loop.time.monotonic", side_effect=lambda: now[0]), \
                patch.object(requester, "get_action", side_effect=get_action):
            loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt", prefix, 100.0)
        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 5.0)
        self.assertFalse(loop._running)
        self.assertEqual(loop._processor.buffer_size, 0)
        self.assertIn("5.001s > 5.000s", loop.tt_rtc_failure_reason)
        loop.tick()
        self.assertEqual(len(requester.calls), 1)
        self.assertEqual(loop._robot.commands, [])

    def test_tt_rtc_rlt_expired_response_budget_stops_before_rpc(self):
        loop, requester, prefix = self._rlt_robot_deadline_loop()
        with patch("main_runtime.control_loop.time.monotonic", return_value=105.001):
            loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt", prefix, 100.0)
        self.assertFalse(loop._running)
        self.assertEqual(requester.calls, [])
        self.assertIn("expired before", loop.tt_rtc_failure_reason)

    def test_tt_rtc_rlt_response_timeout_is_configurable_and_bounded(self):
        loop, requester, prefix = self._rlt_robot_deadline_loop()
        loop._tt_rtc_rlt_response_timeout_s = 1.25
        with patch("main_runtime.control_loop.time.monotonic", return_value=100.05):
            loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt", prefix, 100.0)
        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 1.2)

        loop, requester, prefix = self._rlt_robot_deadline_loop()
        requester.get_action_timeout_s = 0.8
        with patch("main_runtime.control_loop.time.monotonic", return_value=100.05):
            loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt", prefix, 100.0)
        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 0.75)

    def test_tt_rtc_rlt_conditioning_uses_executed_commands_not_raw_reference(self):
        loop, requester, prefix = self._rlt_robot_deadline_loop()
        loop._tt_rtc_rlt_vla_reference = np.full((10, 16), 123.0)
        selected = loop._select_tt_rtc_vla_prefix(prefix)
        np.testing.assert_array_equal(selected, prefix)
        selected[:] = 7.0
        np.testing.assert_array_equal(prefix, np.zeros((6, 16)))

    def test_tt_rtc_rejects_conditioning_that_differs_from_execution_queue(self):
        loop, requester, prefix = self._rlt_robot_deadline_loop()
        loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt",
                                 np.ones_like(prefix), time.monotonic(), prefix, prefix)
        self.assertFalse(loop._running)
        self.assertEqual(requester.calls, [])
        self.assertEqual(loop._processor.buffer_size, 0)
        self.assertIn("must match the queued execution commands", loop.tt_rtc_failure_reason)
        self.assertEqual(loop._robot.commands, [])

    def test_tt_rtc_rlt_response_timeout_rejects_unbounded_values(self):
        for invalid in (0, -1, float('inf'), float('nan')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ControlLoop(object(), tt_rtc_rlt_response_timeout_s=invalid)

    def test_tt_rtc_unexpected_errors_latch_instead_of_killing_worker(self):
        for method in ("_tt_rtc_remaining_timeout_s", "_commit_tt_rtc_chunk_locked"):
            with self.subTest(method=method):
                loop, requester, prefix = self._rlt_robot_deadline_loop()
                with patch.object(loop, method, side_effect=RuntimeError("validation failed")):
                    loop._request_and_buffer("pick", loop._generation, "tt_rtc", "rlt", prefix)
                self.assertFalse(loop._running)
                self.assertEqual(loop._processor.buffer_size, 0)
                self.assertIn("unexpected", loop.tt_rtc_failure_reason)
                calls = len(requester.calls)
                for _ in range(5): loop.tick()
                self.assertEqual(len(requester.calls), calls)
                self.assertEqual(loop._robot.commands, [])

    def test_tt_rtc_bootstrap_uses_normal_timeout_and_requires_explicit_restart(self) -> None:
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=np.zeros((16, 19), dtype=np.float64).reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        requester = FakeRequester(response)
        requester.get_action_timeout_s = 3.0
        loop = ControlLoop(requester=requester)
        loop._running = True
        loop._processor = processor

        clock = [20.0]
        get_action = requester.get_action

        def cold_get_action(*args, **kwargs):
            clock[0] += 2.204
            return get_action(*args, **kwargs)

        with patch("main_runtime.control_loop.time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(requester, "get_action", side_effect=cold_get_action):
            loop._request_and_buffer(
                "pick",
                loop._generation,
                "tt_rtc",
                "base",
                np.empty((0, 19), dtype=np.float64),
                20.0,
            )

        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 3.0)
        self.assertEqual(processor.buffer_size, 16)
        self.assertTrue(loop._running)
        self.assertFalse(loop._tt_rtc_bootstrap_pending)

        # A drained running queue must not acquire a fresh bootstrap budget,
        # even if START is repeated while it is already running.
        processor.clear()
        loop.start()
        loop._request_and_buffer(
            "pick", loop._generation, "tt_rtc", "base", np.empty((0, 19)),
        )
        self.assertEqual(len(requester.calls), 1)
        self.assertFalse(loop._running)
        self.assertIn("buffer exhausted", loop.tt_rtc_failure_reason)

        # Explicit START after the pause permits a new bounded bootstrap.
        loop.start()
        loop._request_and_buffer(
            "pick", loop._generation, "tt_rtc", "base", np.empty((0, 19)),
        )
        self.assertEqual(len(requester.calls), 2)
        self.assertEqual(processor.buffer_size, 16)
        self.assertTrue(loop._running)
        self.assertIsNone(loop.tt_rtc_failure_reason)

    def test_tt_rtc_bootstrap_rejects_response_after_normal_timeout(self) -> None:
        requester = FakeRequester(SimpleNamespace(
            success=True, message="ok", chunk_size=16, action_dim=19,
            action_list=np.zeros((16, 19)).reshape(-1).tolist(),
        ))
        processor = ActionChunkProcessor(
            inference_hz=15.0, control_hz=100.0, postprocess=False,
        )
        loop = ControlLoop(requester=requester)
        loop._processor = processor
        loop.start()
        clock = [20.0]
        get_action = requester.get_action

        def late_get_action(*args, **kwargs):
            clock[0] += 5.001
            return get_action(*args, **kwargs)

        with patch("main_runtime.control_loop.time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(requester, "get_action", side_effect=late_get_action):
            loop._request_and_buffer(
                "pick", loop._generation, "tt_rtc", "base", np.empty((0, 19)), 20.0,
            )

        self.assertAlmostEqual(requester.keyword_calls[-1]["timeout_s"], 5.0)
        self.assertEqual(processor.buffer_size, 0)
        self.assertFalse(loop._running)
        self.assertIn("5.001s > 5.000s", loop.tt_rtc_failure_reason)

    def test_tt_rtc_expired_budget_latches_before_rpc(self) -> None:
        requester = FakeRequester(SimpleNamespace(success=True))
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        prefix = np.zeros((6, 19), dtype=np.float64)
        processor.push_actions(prefix)
        loop = ControlLoop(requester=requester)
        loop._running = True
        loop._processor = processor

        with patch("main_runtime.control_loop.time.monotonic", return_value=35.1):
            loop._request_and_buffer(
                "pick",
                loop._generation,
                "tt_rtc",
                "base",
                prefix,
                30.0,
            )

        self.assertEqual(requester.calls, [])
        self.assertFalse(loop._running)
        self.assertEqual(processor.buffer_size, 0)
        self.assertIn("expired before", loop.tt_rtc_failure_reason)

    def test_tt_rtc_request_failure_latches_pause_and_idles_robot(self) -> None:
        response = SimpleNamespace(
            success=False,
            message="deadline timeout",
            chunk_size=0,
            action_dim=0,
            action_list=[],
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(np.zeros((6, 19), dtype=np.float64))
        requester = FakeRequester(response)
        robot = FakeRobot()
        loop = ControlLoop(requester=requester)
        loop._running = True
        loop._processor = processor
        loop._robot = robot
        loop._action_keys = ["arm"]
        loop._publish_to_robot = True
        generation = loop._generation

        loop._request_and_buffer(
            "pick",
            generation,
            "tt_rtc",
            "base",
            processor.peek_actions(),
        )

        self.assertFalse(loop._running)
        self.assertEqual(loop._generation, generation + 1)
        self.assertEqual(processor.buffer_size, 0)
        self.assertEqual(robot.idles, [["arm"]])
        self.assertIn("deadline timeout", loop.tt_rtc_failure_reason)
        loop.tick()
        self.assertEqual(len(requester.calls), 1)

        loop.start(publish_to_robot=True)
        self.assertTrue(loop._running)
        self.assertIsNone(loop.tt_rtc_failure_reason)

    def test_tt_rtc_invalid_request_prefix_latches_pause_before_rpc(self) -> None:
        response = SimpleNamespace(success=True)
        requester = FakeRequester(response)
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        loop = ControlLoop(requester=requester)
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "base",
            np.zeros((7, 19), dtype=np.float64),
        )

        self.assertFalse(loop._running)
        self.assertEqual(requester.calls, [])
        self.assertIn("prefix invalid", loop.tt_rtc_failure_reason)

    def test_tt_rtc_discards_when_queued_prefix_is_not_captured_suffix(
        self,
    ) -> None:
        prefix = np.arange(6 * 19, dtype=np.float64).reshape(6, 19)
        postfix = 5000.0 + np.arange(10 * 19, dtype=np.float64).reshape(10, 19)
        response_chunk = np.concatenate((prefix, postfix), axis=0)
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=response_chunk.reshape(-1).tolist(),
        )
        replacement = np.full((5, 19), -1.0, dtype=np.float64)
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)

        class ReplacingRequester(FakeRequester):
            def get_action(self, *args, **kwargs):
                processor.clear()
                processor.push_actions(replacement)
                return super().get_action(*args, **kwargs)

        loop = ControlLoop(requester=ReplacingRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "base",
            prefix.copy(),
        )

        self.assertEqual(processor.buffer_size, 0)
        self.assertFalse(loop._running)
        self.assertIn("VLA response rejected", loop.tt_rtc_failure_reason)

    def test_tt_rtc_discards_base_response_with_changed_prefix(self) -> None:
        prefix = np.zeros((6, 19), dtype=np.float64)
        mismatched_chunk = np.zeros((16, 19), dtype=np.float64)
        mismatched_chunk[0, 0] = 1.0
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=16,
            action_dim=19,
            action_list=mismatched_chunk.reshape(-1).tolist(),
        )
        processor = ActionChunkProcessor(
            inference_hz=15.0,
            control_hz=100.0,
            postprocess=False,
        )
        processor.push_actions(prefix)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer(
            "pick",
            loop._generation,
            "tt_rtc",
            "base",
            prefix.copy(),
        )

        self.assertEqual(processor.buffer_size, 0)
        self.assertFalse(loop._running)
        self.assertIn("VLA response rejected", loop.tt_rtc_failure_reason)

    def test_async_mode_buffers_chunk_with_latency_and_buffer_delay(self) -> None:
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=2,
            action_dim=2,
            action_list=[0.1, 0.2, 0.3, 0.4],
        )
        processor = FakeProcessor(buffer_size=50)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer("pick", loop._generation, "async")

        self.assertEqual(len(processor.pushed_chunks), 1)
        self.assertIsNotNone(processor.scheduled_delays[-1])
        self.assertGreaterEqual(processor.scheduled_delays[-1], 0.5)
        self.assertEqual(processor.align_flags[-1], True)

    def test_rlt_switch_commits_only_after_buffer_boundary(self) -> None:
        processor = FakeProcessor(buffer_size=1)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        result = []

        thread = threading.Thread(
            target=lambda: result.append(loop.set_action_policy("rlt", timeout_s=1.0))
        )
        thread.start()
        for _ in range(100):
            if loop._pending_action_policy_mode == "rlt":
                break
            threading.Event().wait(0.001)

        self.assertEqual(loop._active_action_policy_mode, "base")
        self.assertFalse(loop._should_request_actions(processor))
        processor.buffer_size = 0
        with loop._lock:
            loop._commit_pending_action_policy_locked(processor)
        thread.join(timeout=1.0)

        self.assertEqual(result, [(True, "RLT action active")])
        self.assertEqual(loop._active_action_policy_mode, "rlt")

    def test_rlt_switch_is_rejected_for_robot_publish(self) -> None:
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        loop._publish_to_robot = True

        success, message = loop.set_action_policy("rlt", timeout_s=0.0)

        self.assertFalse(success)
        self.assertIn("rlt_robot_override", message)

    def test_rlt_switch_is_allowed_for_robot_with_explicit_override(self) -> None:
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        loop._publish_to_robot = True
        result = []

        thread = threading.Thread(
            target=lambda: result.append(loop.set_action_policy(
                "rlt",
                allow_robot_rlt=True,
                timeout_s=1.0,
            ))
        )
        thread.start()
        for _ in range(100):
            if loop._pending_action_policy_mode == "rlt":
                break
            threading.Event().wait(0.001)
        with loop._lock:
            loop._commit_pending_action_policy_locked(processor)
        thread.join(timeout=1.0)

        self.assertEqual(result, [(True, "RLT action active")])
        self.assertEqual(loop._active_action_policy_mode, "rlt")
        self.assertTrue(loop._active_rlt_robot_override)

    def test_robot_can_confirm_rlt_then_switch_base_and_retry_without_reload(
        self,
    ) -> None:
        processor = FakeProcessor(buffer_size=0)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        loop._publish_to_robot = True
        loaded_robot = loop._robot
        loaded_processor = loop._processor

        denied, _message = loop.set_action_policy("rlt", timeout_s=0.0)
        self.assertFalse(denied)
        self.assertEqual(loop._active_action_policy_mode, "base")

        def switch(target: str, *, allow_robot_rlt: bool = False):
            result = []
            thread = threading.Thread(
                target=lambda: result.append(loop.set_action_policy(
                    target,
                    allow_robot_rlt=allow_robot_rlt,
                    timeout_s=1.0,
                ))
            )
            thread.start()
            for _ in range(100):
                if loop._pending_action_policy_mode == target:
                    break
                threading.Event().wait(0.001)
            with loop._lock:
                loop._commit_pending_action_policy_locked(processor)
            thread.join(timeout=1.0)
            self.assertFalse(thread.is_alive())
            return result[0]

        self.assertEqual(
            switch("rlt", allow_robot_rlt=True),
            (True, "RLT action active"),
        )
        self.assertTrue(loop._active_rlt_robot_override)

        self.assertEqual(switch("base"), (True, "BASE action active"))
        self.assertFalse(loop._active_rlt_robot_override)

        self.assertEqual(
            switch("rlt", allow_robot_rlt=True),
            (True, "RLT action active"),
        )
        self.assertTrue(loop._active_rlt_robot_override)
        self.assertTrue(loop._rlt_enabled)
        self.assertIs(loop._robot, loaded_robot)
        self.assertIs(loop._processor, loaded_processor)

    def test_enabling_robot_publish_drops_unapproved_sim_rlt(self) -> None:
        processor = FakeProcessor(buffer_size=10)
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        loop._active_action_policy_mode = "rlt"

        loop.set_publish_to_robot(True)

        self.assertEqual(loop._active_action_policy_mode, "base")
        self.assertIsNone(loop._pending_action_policy_mode)
        self.assertEqual(processor.clear_count, 1)

    def test_tick_never_publishes_unapproved_rlt_action_to_robot(self) -> None:
        processor = FakeProcessor(
            actions=[np.asarray([0.1, 0.2], dtype=np.float64)],
            buffer_size=1,
        )
        robot = FakeRobot()
        loop = self._make_loop(processor, robot)
        loop._rlt_enabled = True
        loop._active_action_policy_mode = "rlt"
        loop._publish_to_robot = True
        loop._request_thread = threading.current_thread()

        loop.tick()

        self.assertEqual(loop._active_action_policy_mode, "base")
        self.assertEqual(robot.commands, [])
        self.assertEqual(robot.previews, [])
        self.assertEqual(robot.idles, [["arm"]])

    def test_non_finite_base_chunk_is_not_buffered(self) -> None:
        response = SimpleNamespace(
            success=True,
            message="ok",
            chunk_size=1,
            action_dim=2,
            action_list=[0.1, float("nan")],
        )
        processor = FakeProcessor(buffer_size=0)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor

        loop._request_and_buffer("pick", loop._generation, "sync", "base")

        self.assertEqual(processor.pushed_chunks, [])

    def test_invalid_rlt_chunk_falls_back_to_base(self) -> None:
        responses = {
            "failed": SimpleNamespace(success=False, message="engine failed"),
            "empty": SimpleNamespace(
                success=True,
                message="ok",
                chunk_size=0,
                action_dim=19,
                action_list=[],
            ),
            "shape": SimpleNamespace(
                success=True,
                message="ok",
                chunk_size=2,
                action_dim=2,
                action_list=[0.1, 0.2, 0.3],
            ),
            "nan": SimpleNamespace(
                success=True,
                message="ok",
                chunk_size=1,
                action_dim=2,
                action_list=[0.1, float("nan")],
            ),
            "inf": SimpleNamespace(
                success=True,
                message="ok",
                chunk_size=1,
                action_dim=2,
                action_list=[0.1, float("inf")],
            ),
        }
        for name, response in responses.items():
            with self.subTest(name=name):
                processor = FakeProcessor(buffer_size=3)
                loop = ControlLoop(requester=FakeRequester(response))
                loop._running = True
                loop._processor = processor
                loop._active_action_policy_mode = "rlt"
                generation = loop._generation

                loop._request_and_buffer("pick", generation, "sync", "rlt")

                self.assertEqual(loop._active_action_policy_mode, "base")
                self.assertIsNone(loop._pending_action_policy_mode)
                self.assertEqual(loop._generation, generation + 1)
                self.assertEqual(processor.clear_count, 1)
                self.assertEqual(processor.pushed_chunks, [])

    def test_stale_rlt_failure_does_not_change_active_mode(self) -> None:
        response = SimpleNamespace(success=False, message="stale failure")
        processor = FakeProcessor(buffer_size=3)
        loop = ControlLoop(requester=FakeRequester(response))
        loop._running = True
        loop._processor = processor
        loop._active_action_policy_mode = "rlt"

        loop._request_and_buffer("pick", loop._generation - 1, "sync", "rlt")

        self.assertEqual(loop._active_action_policy_mode, "rlt")
        self.assertEqual(processor.clear_count, 0)

    def test_get_action_request_carries_selected_policy_mode(self) -> None:
        response = SimpleNamespace(
            success=False,
            message="stop",
            chunk_size=0,
            action_dim=0,
            action_list=[],
        )
        requester = FakeRequester(response)
        loop = ControlLoop(requester=requester)

        loop._request_and_buffer("pick", loop._generation, "sync", "rlt")

        self.assertEqual(requester.calls, [("pick", "rlt")])


if __name__ == "__main__":
    unittest.main()
