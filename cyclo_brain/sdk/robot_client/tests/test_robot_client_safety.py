#!/usr/bin/env python3

"""Focused fail-closed tests for RobotClient's real-robot boundaries."""

import importlib.util
import sys
import threading
import time
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "robot_client"
    / "robot_client.py"
)
MESSAGES_PATH = MODULE_PATH.parent / "messages" / "__init__.py"
NATIVE_INFERENCE_COMMAND_PATH = (
    Path(__file__).resolve().parents[4]
    / "interfaces"
    / "srv"
    / "InferenceCommand.srv"
)


def _load_robot_client_module():
    """Load RobotClient without requiring ROS/Zenoh/OpenCV on the test host."""
    stubs = {
        "cv2": types.ModuleType("cv2"),
        "zenoh_ros2_sdk": types.ModuleType("zenoh_ros2_sdk"),
        "schema": types.ModuleType("schema"),
    }
    stubs["zenoh_ros2_sdk"].ROS2Publisher = object
    stubs["zenoh_ros2_sdk"].ROS2Subscriber = object
    stubs["zenoh_ros2_sdk"].get_message_class = lambda _name: object
    stubs["schema"].get_image_topics = lambda _section: {}
    stubs["schema"].get_state_groups = lambda _section: {}
    stubs["schema"].get_action_groups = lambda _section: {}
    stubs["schema"].load_robot_section = lambda _robot_type: {}

    previous = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location(
            "robot_client_safety_test_target",
            MODULE_PATH,
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old_module in previous.items():
            if old_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_module


robot_client_module = _load_robot_client_module()
RobotClient = robot_client_module.RobotClient


def _definition_fields(text):
    fields = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or "=" in line:
            continue
        parts = line.split()
        if len(parts) == 2:
            fields.append(tuple(parts))
    return fields


def _command_client():
    client = RobotClient.__new__(RobotClient)
    # These focused tests bypass __init__; keep __del__ from touching transport.
    client._closed = True
    client._action_groups = {
        "mobile": {
            "msg_type": "geometry_msgs/msg/Twist",
            "joint_names": [],
        },
        "arm": {
            "msg_type": "trajectory_msgs/msg/JointTrajectory",
            "joint_names": ["joint_1", "joint_2"],
        },
    }
    client._action_keys = ["mobile", "arm"]
    client._command_publishers = {
        "leader_mobile": object(),
        "leader_arm": object(),
    }
    client._command_joint_names = {
        "leader_mobile": [],
        "leader_arm": ["joint_1", "joint_2"],
    }
    client._cmd_vel_linear_deadband = 0.0
    client._cmd_vel_angular_deadband = 0.0
    client._lock = threading.Lock()
    client._joint_positions_by_name = {"joint_1": 0.0, "joint_2": 0.0}
    received_at = time.monotonic()
    client._joint_position_timestamps_by_name = {
        "joint_1": received_at,
        "joint_2": received_at,
    }
    client._initial_pose_sync_state_max_age_s = 1.0
    client._initial_pose_sync_max_velocity_rad_s = 0.25
    client._published = []
    client._publish_twist = lambda publisher, values: client._published.append(
        ("twist", publisher, np.asarray(values).copy())
    )
    client._publish_joint_trajectory = (
        lambda publisher, names, values, time_from_start_s=0.0: client._published.append(
            (
                "trajectory",
                publisher,
                list(names),
                np.asarray(values).copy(),
                float(time_from_start_s),
            )
        )
    )
    return client


def _observation_client():
    client = RobotClient.__new__(RobotClient)
    # These focused tests bypass __init__; keep __del__ from touching transport.
    client._closed = True
    client._lock = threading.Lock()
    client._config = {
        "cameras": {"head": {}, "left_wrist": {}},
        "joint_groups": {"arm": {}},
        "sensors": {"odom": {}, "optional_sensor": {}},
    }
    client._images = {}
    client._image_timestamps = {}
    client._joint_positions = {}
    client._joint_timestamps = {}
    client._sensors = {}
    client._sensor_timestamps = {}
    return client


class CameraSubscriptionTest(unittest.TestCase):
    def test_camera_selection_preserves_joint_feedback(self):
        config = {
            "cameras": {
                name: {"topic": f"/{name}", "msg_type": "sensor_msgs/msg/CompressedImage"}
                for name in ("head", "wrist")
            },
            "joint_groups": {"arm": {"topic": "/joints", "msg_type": "sensor_msgs/msg/JointState"}},
            "sensors": {},
        }
        for selection, expected in ((None, ["head", "wrist"]), ([], []), (["head"], ["head"])):
            with self.subTest(selection=selection):
                subscriptions = {}
                def subscribe(topic, msg_type, callback):
                    subscriptions[topic] = callback
                    return types.SimpleNamespace(close=lambda: None)
                with patch.object(robot_client_module, "_build_runtime_config", return_value=dict(config)), \
                     patch.object(robot_client_module.robot_schema, "get_urdf_path", return_value=None, create=True), \
                     patch.object(robot_client_module, "ROS2Subscriber", side_effect=subscribe):
                    client = RobotClient("test", camera_names=selection)
                try:
                    self.assertEqual(client.camera_names, expected)
                    self.assertEqual(set(subscriptions), {"/joints", *(f"/{name}" for name in expected)})
                    subscriptions["/joints"](types.SimpleNamespace(
                        name=["joint_1"], position=[0.25], velocity=[], effort=[]))
                    np.testing.assert_array_equal(client.get_joint_positions("arm"), [0.25])
                    self.assertEqual(client._all_ready(), not expected)
                finally:
                    client.close()

    def test_unknown_camera_fails_before_subscribing(self):
        with patch.object(robot_client_module, "ROS2Subscriber") as subscribe:
            with self.assertRaisesRegex(ValueError, "Unknown camera names"):
                RobotClient("test", camera_names=["missing"])
            subscribe.assert_not_called()


class DeferredImageDecodingTest(unittest.TestCase):
    def setUp(self):
        self.client = _observation_client()
        self.client._config = {"cameras": {"head": {}}, "joint_groups": {}, "sensors": {}}
        self.client._defer_image_decoding = True
        self.client._compressed_images = {}
        self.client._image_decode_lock = threading.Lock()
        self.color_patch = patch.object(robot_client_module.cv2, "IMREAD_COLOR", 1, create=True)
        self.color_patch.start()
        self.addCleanup(self.color_patch.stop)

    def receive(self, value, timestamp):
        with patch.object(robot_client_module.time, "time", return_value=timestamp):
            self.client._update_image("head", types.SimpleNamespace(data=bytes([value])))

    def test_fresh_snapshot_decodes_once_and_keeps_next_frame_pending(self):
        self.receive(1, 100.0)
        def decode(data, _):
            self.receive(2, 100.01)
            return data.copy()
        with patch.object(robot_client_module.time, "time", return_value=100.02), \
             patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=decode) as decoder:
            snapshot = self.client.get_fresh_observation(.5, camera_names=["head"], format="bgr")
        np.testing.assert_array_equal(snapshot["images"]["head"], [1])
        self.assertEqual(decoder.call_count, 1)
        self.assertIn("head", self.client._compressed_images)
        snapshot["images"]["head"][0] = 99
        np.testing.assert_array_equal(self.client._images["head"], [1])

    def test_fresh_snapshot_fails_on_stale_and_corrupt_frames(self):
        self.receive(1, 99.0)
        with patch.object(robot_client_module.time, "time", return_value=100.0), \
             patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=lambda data, _: data.copy()):
            with self.assertRaisesRegex(RuntimeError, "stale camera"):
                self.client.get_fresh_observation(.5, format="bgr")
        self.receive(0, 100.0)
        with patch.object(robot_client_module.cv2, "imdecode", create=True, return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Failed to decode"):
                self.client.get_fresh_observation(.5, format="bgr")

    def test_rgb_conversion_does_not_hold_callback_lock(self):
        self.receive(1, 100.0)
        def convert(image, _):
            self.assertTrue(self.client._lock.acquire(blocking=False))
            self.client._lock.release()
            return image.copy()
        with patch.object(robot_client_module.time, "time", return_value=100.01), \
             patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=lambda data, _: data.copy()), \
             patch.object(robot_client_module.cv2, "COLOR_BGR2RGB", 1, create=True), \
             patch.object(robot_client_module.cv2, "cvtColor", create=True, side_effect=convert):
            self.client.get_fresh_observation(.5)

    def test_only_latest_frame_is_decoded_and_freshness_uses_receive_time(self):
        with patch.object(robot_client_module.cv2, "imdecode", create=True,
                          side_effect=lambda data, _: data.copy()) as decode:
            self.receive(1, 10.0)
            self.receive(2, 11.0)
            decode.assert_not_called()
            np.testing.assert_array_equal(self.client.get_image("head"), [2])
            self.client.validate_observation_freshness(.5, now_s=11.1)
            with self.assertRaisesRegex(RuntimeError, "stale camera"):
                self.client.validate_observation_freshness(.5, now_s=12.0)
            self.assertEqual(decode.call_count, 1)

    def test_freshness_uses_time_after_callbacks_during_image_decode(self):
        self.client._config["joint_groups"] = {"arm": {}}
        self.client._config["sensors"] = {"odom": {}}
        clock = [100.0]

        def decode_with_sensor_updates(data, _):
            # Reproduce the reported 8ms update while JPEG decoding releases
            # the GIL. These are fresh observations, not future observations.
            with self.client._lock:
                self.client._joint_positions["arm"] = np.zeros(2)
                self.client._joint_timestamps["arm"] = 100.008
                self.client._sensors["odom"] = {}
                self.client._sensor_timestamps["odom"] = 100.008
            clock[0] = 100.010
            return data.copy()

        self.receive(1, 99.9)
        with patch.object(robot_client_module.time, "time", side_effect=lambda: clock[0]), \
             patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=decode_with_sensor_updates):
            self.client.validate_observation_freshness(.5)
        # Explicit reference times still detect truly future samples.
        with self.assertRaisesRegex(RuntimeError, "future timestamp for joint:arm"):
            self.client.validate_observation_freshness(.5, now_s=100.0)

    def test_decode_time_is_included_in_camera_age(self):
        self.receive(1, 99.6)
        clock = [100.0]
        def slow_decode(data, _):
            clock[0] = 100.2
            return data.copy()
        with patch.object(robot_client_module.time, "time", side_effect=lambda: clock[0]), \
             patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=slow_decode):
            with self.assertRaisesRegex(RuntimeError, "stale camera:head"):
                self.client.validate_observation_freshness(.5)

    def test_corrupt_latest_frame_cannot_reuse_old_decoded_image(self):
        with patch.object(robot_client_module.cv2, "imdecode", create=True, return_value=np.array([1])):
            self.receive(1, 10.0)
            self.client.get_image("head")
        with patch.object(robot_client_module.cv2, "imdecode", create=True, return_value=None):
            self.receive(0, 11.0)
            with self.assertRaisesRegex(RuntimeError, "Failed to decode"):
                self.client.validate_observation_freshness(.5, now_s=11.1)
        self.assertIsNone(self.client.get_image("head"))
        with self.assertRaisesRegex(RuntimeError, "missing camera"):
            self.client.validate_observation_freshness(.5, now_s=11.1)

    def test_observation_read_decodes_only_selected_policy_cameras(self):
        self.receive(1, 10.0)
        self.client._update_image("unused", types.SimpleNamespace(data=b"invalid"))
        with patch.object(robot_client_module.cv2, "imdecode", create=True,
                          side_effect=lambda data, _: data.copy()) as decode:
            result = self.client.get_images(camera_names=["head"])
        self.assertEqual(set(result), {"head"})
        np.testing.assert_array_equal(result["head"], [1])
        self.assertEqual(decode.call_count, 1)
        self.assertIn("unused", self.client._compressed_images)

    def test_new_frame_during_decode_keeps_snapshot_timestamp_and_is_not_lost(self):
        self.receive(1, 10.0)
        def decode_with_arrival(data, _):
            self.receive(2, 11.0)
            return data.copy()
        with patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=decode_with_arrival):
            np.testing.assert_array_equal(self.client.get_image("head"), [1])
        self.assertEqual(self.client._image_timestamps["head"], 10.0)
        with patch.object(robot_client_module.cv2, "imdecode", create=True, side_effect=lambda data, _: data.copy()):
            np.testing.assert_array_equal(self.client.get_image("head"), [2])
        self.assertEqual(self.client._image_timestamps["head"], 11.0)


class PublishActionSafetyTest(unittest.TestCase):
    def test_smoothing_feedback_is_fresh_ordered_and_never_published(self):
        client = _command_client()
        client._joint_positions_by_name = {'joint_1': .25, 'joint_2': -.5}
        np.testing.assert_array_equal(
            client.get_current_action_positions(['mobile', 'arm']), [0, 0, 0, .25, -.5])
        client._joint_position_timestamps_by_name['joint_1'] -= 10
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            client.get_current_action_positions(['arm'])
        self.assertEqual(client._published, [])

    def test_smoothing_limits_follow_urdf_and_selected_action_order(self):
        client = _command_client()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'robot.urdf'
            path.write_text('<robot><joint name="joint_1"><limit lower="-1" upper="2" velocity="3"/></joint>'
                            '<joint name="joint_2"><limit lower="-2" upper="1" velocity="4"/></joint></robot>')
            client._urdf_path = str(path)
            result = client.get_action_joint_limits(['arm', 'mobile'])
            self.assertEqual(len(result), 5)
            self.assertEqual(result[0], dict(name='joint_1', lower=-1, upper=2, velocity=3))
            self.assertEqual(result[1]['name'], 'joint_2')
            self.assertEqual(result[2]['name'], '')
        self.assertEqual(client._published, [])

    def test_policy_handoff_ramp_starts_at_feedback_and_respects_velocity(self):
        client = _command_client()
        client._joint_positions_by_name = {
            "joint_1": 0.25,
            "joint_2": -0.5,
        }

        ramp, duration = client.build_policy_handoff_ramp(
            np.array([0.3, -0.2, 0.1, 1.0, 0.0]),
            sample_hz=10.0,
        )

        np.testing.assert_allclose(ramp[0], [0.0, 0.0, 0.0, 0.25, -0.5])
        np.testing.assert_allclose(ramp[-1], [0.3, -0.2, 0.1, 1.0, 0.0])
        self.assertEqual(duration, 3.0)
        self.assertLessEqual(
            np.max(np.abs(np.diff(ramp[:, 3:], axis=0))) * 10.0,
            0.25 + 1e-12,
        )

    def test_policy_handoff_rejects_excessive_displacement(self):
        client = _command_client()

        with self.assertRaisesRegex(RuntimeError, "exceeding"):
            client.build_policy_handoff_ramp(
                np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
                sample_hz=15.0,
                maximum_duration_s=1.0,
            )

    def test_valid_vector_is_fully_partitioned_and_published(self):
        client = _command_client()

        client.publish_action(np.array([0.1, 0.2, 0.3, 1.0, 2.0]))

        self.assertEqual([entry[0] for entry in client._published], ["twist", "trajectory"])
        np.testing.assert_array_equal(client._published[0][2], [0.1, 0.2, 0.3])
        self.assertEqual(client._published[1][2], ["joint_1", "joint_2"])
        np.testing.assert_array_equal(client._published[1][3], [1.0, 2.0])

    def test_unknown_key_fails_before_any_publish(self):
        client = _command_client()

        with self.assertRaisesRegex(ValueError, "unknown action key"):
            client.publish_action([0.1, 0.2, 0.3, 1.0], ["mobile", "unknown"])

        self.assertEqual(client._published, [])

    def test_unavailable_later_publisher_fails_before_any_publish(self):
        client = _command_client()
        del client._command_publishers["leader_arm"]

        with self.assertRaisesRegex(RuntimeError, "publisher unavailable"):
            client.publish_action([0.1, 0.2, 0.3, 1.0, 2.0])

        self.assertEqual(client._published, [])

    def test_short_or_extra_values_fail_before_any_publish(self):
        for values in ([0.0] * 4, [0.0] * 6):
            with self.subTest(width=len(values)):
                client = _command_client()
                with self.assertRaisesRegex(ValueError, "action width mismatch"):
                    client.publish_action(values)
                self.assertEqual(client._published, [])

    def test_non_finite_values_fail_before_any_publish(self):
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(value=invalid):
                client = _command_client()
                values = [0.0, 0.0, 0.0, 0.0, invalid]
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    client.publish_action(values)
                self.assertEqual(client._published, [])

    def test_alias_collision_and_empty_selection_are_rejected(self):
        client = _command_client()
        with self.assertRaisesRegex(ValueError, "duplicate action key"):
            client.publish_action([0.0] * 6, ["mobile", "odometry"])
        self.assertEqual(client._published, [])

        with self.assertRaisesRegex(ValueError, "at least one"):
            client.publish_action([], [])
        self.assertEqual(client._published, [])


class ObservationFreshnessSafetyTest(unittest.TestCase):
    def test_unused_camera_does_not_block_but_required_camera_is_checked(self):
        client = _observation_client()
        client._images = {"head": object()}
        client._image_timestamps = {"head": 99.9}
        client._joint_positions = {"arm": np.zeros(2)}
        client._joint_timestamps = {"arm": 99.9}
        client._sensors = {"odom": {}}
        client._sensor_timestamps = {"odom": 99.9}
        client.validate_observation_freshness(0.5, now_s=100, camera_names=["head"])
        with self.assertRaisesRegex(RuntimeError, "missing camera:left_wrist"):
            client.validate_observation_freshness(0.5, now_s=100)
        client._image_timestamps["head"] = 98
        with self.assertRaisesRegex(RuntimeError, "stale camera:head"):
            client.validate_observation_freshness(0.5, now_s=100, camera_names=["head"])

    def test_all_configured_policy_observations_are_fresh(self):
        client = _observation_client()
        client._images = {"head": object(), "left_wrist": object()}
        client._image_timestamps = {"head": 99.90, "left_wrist": 99.95}
        client._joint_positions = {"arm": np.zeros(2)}
        client._joint_timestamps = {"arm": 99.85}
        client._sensors = {"odom": {"position": np.zeros(3)}}
        client._sensor_timestamps = {"odom": 99.81}

        # The unrelated optional sensor is intentionally not a policy gate.
        client.validate_observation_freshness(0.2, now_s=100.0)

    def test_missing_observations_and_timestamps_are_reported_together(self):
        client = _observation_client()
        client._images = {"head": object()}
        client._image_timestamps = {"head": 100.0}
        client._joint_positions = {"arm": np.zeros(2)}

        with self.assertRaises(RuntimeError) as caught:
            client.validate_observation_freshness(0.5, now_s=100.0)

        message = str(caught.exception)
        self.assertIn("missing camera:left_wrist", message)
        self.assertIn("missing timestamp for joint:arm", message)
        self.assertIn("missing odom", message)

    def test_stale_future_and_invalid_timestamps_fail_closed(self):
        client = _observation_client()
        client._images = {"head": object(), "left_wrist": object()}
        client._image_timestamps = {"head": 98.0, "left_wrist": 101.0}
        client._joint_positions = {"arm": np.zeros(2)}
        client._joint_timestamps = {"arm": 99.9}
        client._sensors = {"odom": {"position": np.zeros(3)}}
        client._sensor_timestamps = {"odom": np.nan}

        with self.assertRaises(RuntimeError) as caught:
            client.validate_observation_freshness(0.5, now_s=100.0)

        message = str(caught.exception)
        self.assertIn("stale camera:head (2.000s old)", message)
        self.assertIn("future timestamp for camera:left_wrist", message)
        self.assertIn("invalid timestamp for sensor:odom", message)

    def test_invalid_threshold_is_rejected(self):
        client = _observation_client()
        for max_age in (-0.1, np.nan, np.inf, "bad"):
            with self.subTest(max_age=max_age):
                with self.assertRaisesRegex(ValueError, "max_age_s"):
                    client.validate_observation_freshness(max_age, now_s=100.0)


class InitialPoseSyncSafetyTest(unittest.TestCase):
    def test_minimum_duration_is_used_for_a_near_target(self):
        client = _command_client()

        duration = client.publish_initial_pose_sync(
            [9.0, 9.0, 9.0, 0.1, 0.2],
            minimum_duration_s=5.0,
        )

        self.assertEqual(duration, 5.0)
        self.assertEqual(client._published[0][0], "twist")
        self.assertEqual(client._published[1][0], "trajectory")
        self.assertEqual(client._published[1][4], 5.0)

    def test_duration_extends_to_respect_joint_velocity_limit(self):
        client = _command_client()

        duration = client.publish_initial_pose_sync(
            [9.0, 9.0, 9.0, 2.0, -1.0],
            minimum_duration_s=2.0,
        )

        self.assertEqual(duration, 8.0)
        self.assertEqual(client._published[1][4], 8.0)

    def test_required_duration_above_safety_limit_fails_before_publish(self):
        client = _command_client()

        with self.assertRaisesRegex(RuntimeError, "exceeding the 60.000s"):
            client.publish_initial_pose_sync(
                [0.0, 0.0, 0.0, 16.0, 0.0],
                minimum_duration_s=1.0,
            )

        self.assertEqual(client._published, [])

    def test_stale_joint_state_fails_before_twist_or_position_publish(self):
        client = _command_client()
        stale_at = time.monotonic() - 1.1
        client._joint_position_timestamps_by_name = {
            "joint_1": stale_at,
            "joint_2": stale_at,
        }

        with self.assertRaisesRegex(RuntimeError, "current joint state stale"):
            client.publish_initial_pose_sync(
                [1.0, 2.0, 3.0, 0.0, 0.0],
                minimum_duration_s=5.0,
            )

        self.assertEqual(client._published, [])


class InferenceCommandDefinitionTest(unittest.TestCase):
    def test_embedded_service_fields_match_native_definition(self):
        spec = importlib.util.spec_from_file_location(
            "robot_client_message_definitions_test_target",
            MESSAGES_PATH,
        )
        messages = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(messages)
        native_request, native_response = (
            NATIVE_INFERENCE_COMMAND_PATH.read_text(encoding="utf-8").split(
                "---", 1
            )
        )

        self.assertEqual(
            _definition_fields(messages.INFERENCE_COMMAND_REQUEST_DEF),
            _definition_fields(native_request),
        )
        self.assertEqual(
            _definition_fields(messages.INFERENCE_COMMAND_RESPONSE_DEF),
            _definition_fields(native_response),
        )

if __name__ == "__main__":
    unittest.main()
