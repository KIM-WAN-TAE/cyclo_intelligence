#!/usr/bin/env python3

from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from types import SimpleNamespace


_MODULE_BACKUPS = {}


def _install_module_stub(name: str, **attributes) -> None:
    _MODULE_BACKUPS[name] = sys.modules.get(name)
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules.setdefault(name, module)


class _Stub:
    pass


_install_module_stub("cyclo_data.recorder.session_manager", DataManager=_Stub)
_install_module_stub("cyclo_data.hub.endpoint_store", HFEndpointStore=_Stub)
_install_module_stub("cyclo_data.recorder.replay_handler", ReplayDataHandler=_Stub)
_install_module_stub(
    "cyclo_data.visualization.video_file_server",
    VideoFileServer=_Stub,
)

from interfaces.msg import InferenceStatus  # noqa: E402
from orchestrator.orchestrator_node import OrchestratorNode  # noqa: E402

for _module_name, _previous_module in _MODULE_BACKUPS.items():
    if _previous_module is None:
        sys.modules.pop(_module_name, None)
    else:
        sys.modules[_module_name] = _previous_module


class FakeInferenceStatusPublisher:
    def __init__(self) -> None:
        self.phases = []
        self.inferencing = threading.Event()

    def publish(self, msg) -> None:
        snapshot = (msg.inference_phase, msg.robot_type, msg.error)
        self.phases.append(snapshot)
        if msg.inference_phase == InferenceStatus.INFERENCING:
            self.inferencing.set()


class FakeLogger:
    def warning(self, *_args, **_kwargs) -> None:
        pass


class FakeInferenceClient:
    CMD_START = 1
    CMD_PAUSE = 2
    CMD_STOP = 4

    def __init__(self, order=None) -> None:
        self.results = []
        self.calls = []
        self.order = order

    def inference_command(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.order is not None:
            self.order.append("pause_runtime" if command == self.CMD_PAUSE else command)
        if self.results:
            return self.results.pop(0)
        return SimpleNamespace(success=True, message="ok", data={})


class FakeArbiter:
    def __init__(self, order=None) -> None:
        self.calls = []
        self.order = order

    def call(self, command):
        self.calls.append(command)
        if self.order is not None:
            self.order.append(command)
        return SimpleNamespace(success=True, message="ok")


class InitialPoseSyncOrchestratorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeInferenceClient()
        self.node = OrchestratorNode.__new__(OrchestratorNode)
        self.node._state_lock = threading.RLock()
        self.node.container_service_client = self.client
        self.node._initial_pose_sync_status_timer = None
        self.node._initial_pose_sync_status_generation = 0
        self.node._initial_pose_sync_hold_pending = False
        self.node._loaded_inference_publish_to_robot = False
        self.node._command_arbiter = FakeArbiter()
        self.node.communicator = None
        self.node.inference_status_publisher = FakeInferenceStatusPublisher()
        self.node.robot_type = "test_robot"
        self.node.get_logger = lambda: FakeLogger()

    def tearDown(self) -> None:
        self.node._cancel_initial_pose_sync_status()

    def test_minimum_duration_defaults_and_validates(self) -> None:
        self.assertEqual(
            self.node._initial_pose_sync_from_task_info(SimpleNamespace()),
            (False, 5.0),
        )
        self.assertEqual(
            self.node._initial_pose_sync_from_task_info(SimpleNamespace(
                initial_pose_sync=True,
                initial_pose_sync_duration_s=3.5,
            )),
            (True, 3.5),
        )
        with self.assertRaisesRegex(ValueError, "between 1.0 and 60.0"):
            self.node._initial_pose_sync_from_task_info(SimpleNamespace(
                initial_pose_sync=True,
                initial_pose_sync_duration_s=0.5,
            ))

    def test_status_sequence_uses_effective_duration(self) -> None:
        self.node._publish_inference_phase(InferenceStatus.LOADING)
        self.node._begin_initial_pose_sync_status(self.client, 0.01)

        self.assertTrue(
            self.node.inference_status_publisher.inferencing.wait(timeout=0.5)
        )
        self.assertEqual(
            [
                phase for phase, _robot, _error
                in self.node.inference_status_publisher.phases
            ],
            [
                InferenceStatus.LOADING,
                InferenceStatus.SYNCING,
                InferenceStatus.INFERENCING,
            ],
        )

    def test_latest_inference_status_is_republished_for_late_subscribers(self) -> None:
        self.node._publish_inference_phase(
            InferenceStatus.PAUSED,
            error="operator pause",
        )
        self.node.inference_status_publisher.phases.clear()

        self.node._republish_inference_status()

        self.assertEqual(
            self.node.inference_status_publisher.phases,
            [(InferenceStatus.PAUSED, "test_robot", "operator pause")],
        )

    def test_cancelled_timer_cannot_publish_a_stale_completion(self) -> None:
        self.node._begin_initial_pose_sync_status(self.client, 0.02)
        self.node._cancel_initial_pose_sync_status()

        time.sleep(0.05)
        self.assertEqual(
            [
                phase for phase, _robot, _error
                in self.node.inference_status_publisher.phases
            ],
            [InferenceStatus.SYNCING],
        )

    def test_hold_failure_remains_retryable(self) -> None:
        self.client.results = [
            SimpleNamespace(success=False, message="joint state stale"),
            SimpleNamespace(success=True, message="paused"),
        ]
        self.node._begin_initial_pose_sync_status(self.client, 60.0)

        failed = self.node._pause_inference_client(self.client)
        self.assertFalse(failed.success)
        self.assertTrue(self.node._initial_pose_sync_hold_pending)
        self.assertEqual(
            self.node.inference_status_publisher.phases[-1],
            (InferenceStatus.SYNCING, "test_robot", "joint state stale"),
        )

        succeeded = self.node._pause_inference_client(self.client)
        self.assertTrue(succeeded.success)
        self.assertFalse(self.node._initial_pose_sync_hold_pending)

    def test_normal_policy_pause_closes_arbiter_route_first(self) -> None:
        order = []
        self.client.order = order
        self.node._command_arbiter = FakeArbiter(order)
        self.node.robot_type = "f2"
        self.node._loaded_inference_publish_to_robot = True

        result = self.node._pause_inference_client(self.client)

        self.assertTrue(result.success)
        self.assertEqual(order, ["select_none", "pause_runtime"])

    def test_pause_is_idempotent_when_runtime_is_already_stopped(self) -> None:
        self.client.results = [SimpleNamespace(
            success=False,
            message="not running",
            data={},
        )]
        self.node.robot_type = "f2"
        self.node._loaded_inference_publish_to_robot = True

        result = self.node._pause_inference_client(self.client)

        self.assertTrue(result.success)
        self.assertEqual(result.message, "already stopped")
        self.assertEqual(self.node._command_arbiter.calls, ["select_none"])

    def test_deploy_target_is_part_of_runtime_signature(self) -> None:
        common = {
            "policy_path": "/models/policy",
            "acceleration_mode": "pytorch",
            "acceleration_engine_path": "",
            "action_request_mode": "tt_rtc",
            "rlt_enabled": True,
            "rlt_bundle_path": "/models/rlt",
            "initial_pose_sync": True,
            "initial_pose_sync_duration_s": 5.0,
        }

        simulation = self.node._inference_runtime_signature(
            publish_to_robot=False,
            **common,
        )
        robot = self.node._inference_runtime_signature(
            publish_to_robot=True,
            **common,
        )

        self.assertNotEqual(simulation, robot)
        self.assertTrue(self.node._inference_resume_requires_reload(
            "Deploy Target differs from the loaded policy; STOP, UNLOAD, "
            "then LOAD again with the requested simulation/robot target"
        ))

    def test_initial_pose_sync_emits_hold_before_closing_route(self) -> None:
        order = []
        self.client.order = order
        self.node._command_arbiter = FakeArbiter(order)
        self.node.robot_type = "f2"
        self.node._loaded_inference_publish_to_robot = True
        self.node._begin_initial_pose_sync_status(self.client, 60.0)

        result = self.node._pause_inference_client(self.client)

        self.assertTrue(result.success)
        self.assertEqual(order, ["pause_runtime", "select_none"])

    def test_deferred_activation_uses_second_start_duration(self) -> None:
        self.client.results = [SimpleNamespace(
            success=True,
            message="running",
            data={"initial_pose_sync_duration_s": 8.0},
        )]

        success, message, duration_s = (
            self.node._activate_deferred_initial_pose_sync(self.client, 7.5)
        )

        self.assertTrue(success)
        self.assertEqual(message, "")
        self.assertEqual(duration_s, 8.0)
        self.assertEqual(
            self.client.calls,
            [(FakeInferenceClient.CMD_START, {"publish_to_robot": True})],
        )

    def test_deferred_activation_failure_pauses_and_selects_none(self) -> None:
        self.client.results = [
            SimpleNamespace(success=False, message="activation failed", data={}),
            SimpleNamespace(success=True, message="paused", data={}),
        ]

        success, message, duration_s = (
            self.node._activate_deferred_initial_pose_sync(self.client, 8.0)
        )

        self.assertFalse(success)
        self.assertIn("activation failed", message)
        self.assertEqual(duration_s, 0.0)
        self.assertEqual(self.node._command_arbiter.calls, ["select_none"])


if __name__ == "__main__":
    unittest.main()
