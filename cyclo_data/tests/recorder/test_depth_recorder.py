"""Focused tests for configurable lossless depth capture."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "cyclo_data"))

for _name in ("rclpy", "rclpy.callback_groups", "rclpy.node", "rclpy.qos",
              "sensor_msgs", "sensor_msgs.msg"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["rclpy.callback_groups"].CallbackGroup = object
sys.modules["rclpy.callback_groups"].ReentrantCallbackGroup = object
sys.modules["rclpy.node"].Node = object
sys.modules["rclpy.qos"].DurabilityPolicy = types.SimpleNamespace(VOLATILE=1)
sys.modules["rclpy.qos"].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
sys.modules["rclpy.qos"].ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
sys.modules["rclpy.qos"].QoSProfile = lambda **kwargs: types.SimpleNamespace(**kwargs)
sys.modules["sensor_msgs.msg"].Image = object

from cyclo_data.recorder.depth_recorder import DepthVideoRecorder  # noqa: E402

from cyclo_data.recorder import depth_format as df  # noqa: E402
from cyclo_data.recorder import depth_recorder as recorder_module  # noqa: E402


class _Node:
    def __init__(self):
        self.callbacks = {}
        self.logs = []
        self._now = 1_000_000_000

    def create_subscription(self, _msg_type, topic, callback, *_args, **_kwargs):
        self.callbacks[topic] = callback
        return topic

    def destroy_subscription(self, topic):
        self.callbacks.pop(topic, None)

    def get_clock(self):
        self._now += 1_000_000
        return types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=self._now))

    def get_logger(self):
        log = lambda level: lambda message: self.logs.append((level, str(message)))
        return types.SimpleNamespace(
            info=log("info"), warn=log("warning"), warning=log("warning"),
            error=log("error"))


def _config(topic, width, height, fps):
    return {
        "topic": topic,
        "camera_info_topic": topic.rsplit("/", 1)[0] + "/camera_info",
        "width": width,
        "height": height,
        "nominal_fps": fps,
        "frames_per_chunk": 2,
        "zstd_level": 1,
        "min_free_bytes": 0,
        "abort_free_bytes": 0,
    }


def _cameras():
    return {
        "head_depth": _config("/head/depth/image", 8, 4, 12.5),
        "left_wrist_depth": _config("/left/depth/image", 4, 3, 30.0),
    }


def _image(width, height, *, stamp_ns=1_000_000_000, encoding="16UC1",
           big_endian=False, padding=0, values=None):
    if values is None:
        values = np.arange(width * height, dtype=np.uint16).reshape(height, width)
    values = np.asarray(values, dtype=np.uint16).reshape(height, width)
    dtype = ">u2" if big_endian else "<u2"
    packed_step = width * 2
    step = packed_step + padding
    rows = [
        values[row].astype(dtype).tobytes() + b"\xAB" * padding
        for row in range(height)
    ]
    return types.SimpleNamespace(
        encoding=encoding,
        width=width,
        height=height,
        step=step,
        is_bigendian=big_endian,
        data=b"".join(rows),
        header=types.SimpleNamespace(stamp=types.SimpleNamespace(
            sec=stamp_ns // 1_000_000_000,
            nanosec=stamp_ns % 1_000_000_000)),
    )


def test_builds_one_persistent_subscription_per_configured_camera():
    node = _Node()
    recorder = DepthVideoRecorder(node=node, cameras=_cameras())

    assert set(node.callbacks) == {"/head/depth/image", "/left/depth/image"}
    assert recorder._streams["head_depth"].nominal_fps == 12.5
    assert (recorder._streams["left_wrist_depth"].width,
            recorder._streams["left_wrist_depth"].height) == (4, 3)

    recorder.close()
    assert node.callbacks == {}


def test_compacts_padding_and_big_endian_without_changing_values():
    recorder = DepthVideoRecorder(node=_Node(), cameras=_cameras())
    stream = recorder._streams["head_depth"]
    values = np.arange(32, dtype=np.uint16).reshape(4, 8)

    packed = recorder._compact_frame(
        stream, _image(8, 4, values=values, big_endian=True, padding=6))

    assert np.array_equal(np.frombuffer(packed, dtype="<u2").reshape(4, 8), values)
    with pytest.raises(ValueError, match="dimensions"):
        recorder._compact_frame(stream, _image(4, 3))


def test_two_cameras_write_independent_configured_bundles(tmp_path):
    node = _Node()
    recorder = DepthVideoRecorder(node=node, cameras=_cameras())
    recorder.start_episode(tmp_path, segment_index=7)

    expected = {}
    for name, stream in recorder._streams.items():
        values = np.arange(stream.width * stream.height, dtype=np.uint16)
        expected[name] = values.astype("<u2").tobytes()
        node.callbacks[stream.topic](_image(
            stream.width, stream.height, values=values,
            stamp_ns=1_000_000_000))

    stats = recorder.stop_episode()
    assert set(stats) == {"head_depth", "left_wrist_depth"}
    for name, config in _cameras().items():
        bundle = tmp_path / df.DEPTH_DIR_NAME / name
        manifest = df.read_manifest(bundle)[1]
        assert stats[name]["status"] == df.STATUS_PENDING
        assert manifest["camera_name"] == name
        assert (manifest["width"], manifest["height"]) == (
            config["width"], config["height"])
        assert manifest["nominal_fps"] == config["nominal_fps"]
        assert manifest["segment_index"] == 7
        assert list(df.iter_depth_spool(
            bundle / df.SPOOL_FILENAME,
            config["width"] * config["height"] * 2)) == [expected[name]]


def test_invalid_input_fails_only_its_camera(tmp_path):
    node = _Node()
    recorder = DepthVideoRecorder(node=node, cameras=_cameras())
    recorder.start_episode(tmp_path)

    node.callbacks["/head/depth/image"](_image(8, 4, encoding="32FC1"))
    node.callbacks["/left/depth/image"](_image(4, 3))
    stats = recorder.stop_episode()

    assert stats["head_depth"]["status"] == df.STATUS_FAILED
    assert stats["left_wrist_depth"]["status"] == df.STATUS_PENDING
    assert any("head_depth" in warning for warning in recorder.recording_warnings())


def test_queue_drop_marks_only_that_camera_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("CYCLO_DEPTH_RECORDER_QUEUE_MAX", "1")
    node = _Node()
    recorder = DepthVideoRecorder(node=node, cameras={"head_depth": _cameras()["head_depth"]})

    def wait_for_stop(_stream, _generation, _queue, stop_requested):
        stop_requested.wait(timeout=2.0)

    recorder._staging_loop = wait_for_stop
    recorder.start_episode(tmp_path)
    callback = node.callbacks["/head/depth/image"]
    callback(_image(8, 4))
    callback(_image(8, 4, stamp_ns=2_000_000_000))

    assert any("full queue" in warning for warning in recorder.recording_warnings())
    assert recorder.stop_episode()["head_depth"]["status"] == df.STATUS_FAILED


def test_low_disk_is_reported_per_camera_without_failing_start(tmp_path, monkeypatch):
    cameras = _cameras()
    cameras["head_depth"]["min_free_bytes"] = 10
    monkeypatch.setattr(recorder_module, "free_bytes", lambda _path: 0)
    recorder = DepthVideoRecorder(node=_Node(), cameras=cameras)

    recorder.start_episode(tmp_path)
    stats = recorder.stop_episode()

    assert stats["head_depth"]["status"] == df.STATUS_SKIPPED_LOW_DISK
    assert stats["left_wrist_depth"]["status"] == df.STATUS_NOT_REQUIRED


def test_reconfigure_and_lifecycle_guards(tmp_path):
    node = _Node()
    recorder = DepthVideoRecorder(node=node, cameras=_cameras())
    recorder.start_episode(tmp_path)
    with pytest.raises(RuntimeError, match="already recording"):
        recorder.start_episode(tmp_path)
    with pytest.raises(RuntimeError, match="Cannot reconfigure"):
        recorder.reconfigure({})
    recorder.stop_episode()

    recorder.reconfigure({"right_wrist_depth": _config("/right/depth/image", 6, 2, 20.0)})
    assert set(node.callbacks) == {"/right/depth/image"}
