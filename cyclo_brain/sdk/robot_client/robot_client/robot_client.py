#!/usr/bin/env python3
#
# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Dongyun Kim

"""
RobotClient - High-level abstraction for robot sensor data and control.

Provides simple Python API over zenoh_ros2_sdk, hiding all Zenoh/ROS2 details.
Users only need to specify robot type to get automatic topic subscription.
"""
import os
import sys
import time
import threading
import logging
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Union

import numpy as np
import cv2

# Add zenoh_ros2_sdk to path if not already available
_SDK_PATH = os.environ.get("ZENOH_SDK_PATH", "")
if _SDK_PATH and _SDK_PATH not in sys.path:
    sys.path.insert(0, _SDK_PATH)

from zenoh_ros2_sdk import ROS2Publisher, ROS2Subscriber, get_message_class  # noqa: E402


# -- robot config schema helper -----------------------------------------------
# shared/robot_configs/ is bind-mounted into the policy container at
# /orchestrator_config/, so schema.py lands beside the per-robot yamls.
# The module is intentionally self-contained (no `shared` package
# imports) so it can be picked up as a standalone file from that mount.
_SCHEMA_DIR = os.environ.get("ORCHESTRATOR_CONFIG_PATH", "/orchestrator_config")
if os.path.isdir(_SCHEMA_DIR) and _SCHEMA_DIR not in sys.path:
    sys.path.insert(0, _SCHEMA_DIR)
try:
    import schema as robot_schema  # type: ignore[import-not-found]
except ImportError:
    _src = Path(__file__).resolve()
    for _parent in _src.parents:
        _cand = _parent / "shared" / "robot_configs"
        if _cand.is_dir():
            sys.path.insert(0, str(_cand))
            break
    import schema as robot_schema  # type: ignore[import-not-found]


logger = logging.getLogger("robot_client")


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", name, raw, default)
        return default


def _deadband(value: float, threshold: float) -> float:
    return 0.0 if abs(value) < threshold else value


def _build_runtime_config(section: dict) -> dict:
    """Translate the VLA-semantic schema into the cameras/joint_groups/
    sensors shape the RobotClient + inference engines consume.

    * ``observation.images``  → ``cameras``.
    * ``observation.state.<g>`` with JointState msg_type → physical
      follower joint group named ``follower_<g>``.
    * ``observation.state.<g>`` with Odometry msg_type   → ``sensors["odom"]``
      (treated as a sensor-backed state modality by GR00T).
    * Each ``action.<modality>`` (excluding mobile/Twist) gets a SYNTHETIC
      ``follower_<modality>`` joint_group with ``parent`` pointing at the
      first physical follower; ``_update_joint`` slices the parent's
      message by the action's ``joint_names`` to populate it.
    """
    cameras = robot_schema.get_image_topics(section)
    state_groups = robot_schema.get_state_groups(section)
    action_groups = robot_schema.get_action_groups(section)

    joint_groups: dict = {}
    sensors: dict = {}
    physical_follower_name: Optional[str] = None

    for name, cfg in state_groups.items():
        msg_type = cfg["msg_type"]
        if msg_type == "sensor_msgs/msg/JointState":
            group_name = f"follower_{name}"
            joint_groups[group_name] = {
                "topic": cfg["topic"],
                "msg_type": msg_type,
                "role": "follower",
                "joint_names": list(cfg["joint_names"]),
            }
            if physical_follower_name is None:
                physical_follower_name = group_name
        elif msg_type == "nav_msgs/msg/Odometry":
            sensors["odom"] = {
                "topic": cfg["topic"],
                "msg_type": msg_type,
            }
        else:
            # Unknown state msg_type — keep it in joint_groups for
            # diagnostics; subscribers will pick it up via the generic
            # JointState callback unless a more specific shape lands.
            joint_groups[f"follower_{name}"] = {
                "topic": cfg["topic"],
                "msg_type": msg_type,
                "role": "follower",
                "joint_names": list(cfg["joint_names"]),
            }

    if physical_follower_name is not None:
        for modality, cfg in action_groups.items():
            if cfg["msg_type"] == "geometry_msgs/msg/Twist":
                # action.mobile is command-only; observation RobotClient
                # instances stay read-only.
                continue
            child_name = f"follower_{modality}"
            if child_name in joint_groups:
                # A physical follower already covers this modality.
                continue
            joint_groups[child_name] = {
                "parent": physical_follower_name,
                "role": "follower",
                "joint_names": list(cfg["joint_names"]),
            }

    return {
        "cameras": cameras,
        "joint_groups": joint_groups,
        "sensors": sensors,
    }


# Compatibility re-export for older engine code. Same VLA-semantic section in,
# same runtime-config dict out.
def derive_robot_config(section: dict) -> dict:
    return _build_runtime_config(section)


class RobotClient:
    """High-level robot interface over zenoh_ros2_sdk.

    Usage:
        robot = RobotClient("ffw_sg2_rev1")
        robot.wait_for_ready(timeout=10.0)
        images = robot.get_images()
        joints = robot.get_joint_positions()
    """

    def __init__(
        self,
        robot_type: str,
        sync_check: bool = False,
        sync_threshold_ms: float = 33.0,
        router_ip: str = "127.0.0.1",
        router_port: int = 7447,
        domain_id: Optional[int] = None,
        enable_command_publishers: bool = False,
        enable_preview_publisher: bool = False,
        camera_names: Optional[list[str]] = None,
        defer_image_decoding: bool = False,
    ):
        self._closed = True  # Validation may fail before transport is initialized.
        section = robot_schema.load_robot_section(robot_type)
        # Phase 4: yaml is VLA-semantic (observation.images / state +
        # action.<modality>). _build_runtime_config translates that into
        # the cameras / joint_groups / sensors shape RobotClient and the
        # downstream inference engines have always consumed.
        self._config = _build_runtime_config(section)
        # None retains all cameras for observation clients. Control-only
        # clients pass [] to avoid decoding a second copy of every image.
        if camera_names is not None:
            cameras = self._config.get("cameras", {})
            unknown = set(camera_names) - cameras.keys()
            if unknown:
                raise ValueError(f"Unknown camera names: {sorted(unknown)}")
            self._config["cameras"] = {name: cameras[name] for name in camera_names}

        self._robot_type = robot_type
        self._sync_check = sync_check
        self._sync_threshold_ms = sync_threshold_ms
        self._router_ip = router_ip
        self._router_port = router_port
        self._domain_id = domain_id
        self._enable_command_publishers = bool(enable_command_publishers)
        self._enable_preview_publisher = bool(enable_preview_publisher)
        self._defer_image_decoding = bool(defer_image_decoding)
        self._action_groups = robot_schema.get_action_groups(section)
        self._urdf_path = robot_schema.get_urdf_path(section)

        # Thread-safe data stores
        self._lock = threading.Lock()
        self._images: dict[str, np.ndarray] = {}
        self._image_timestamps: dict[str, float] = {}
        self._compressed_images: dict[str, tuple[bytes, float]] = {}
        self._image_decode_lock = threading.Lock()
        self._joint_positions: dict[str, np.ndarray] = {}
        self._joint_velocities: dict[str, np.ndarray] = {}
        self._joint_efforts: dict[str, np.ndarray] = {}
        self._joint_timestamps: dict[str, float] = {}
        self._joint_positions_by_name: dict[str, float] = {}
        self._joint_position_timestamps_by_name: dict[str, float] = {}
        self._sensors: dict[str, dict] = {}
        self._sensor_timestamps: dict[str, float] = {}
        self._task_instruction: str = ""

        self._subscribers: list = []
        self._command_publishers: dict[str, ROS2Publisher] = {}
        self._preview_publisher: Optional[ROS2Publisher] = None
        self._command_msg_types: dict[str, str] = {}
        self._command_joint_names: dict[str, list[str]] = {}
        self._action_keys = sorted(self._action_groups.keys())
        self._cmd_vel_linear_deadband = max(
            0.0,
            _float_env("CMD_VEL_LINEAR_DEADBAND", 0.0),
        )
        self._cmd_vel_angular_deadband = max(
            0.0,
            _float_env("CMD_VEL_ANGULAR_DEADBAND", 0.0),
        )
        self._initial_pose_sync_state_max_age_s = _float_env(
            "INITIAL_POSE_SYNC_STATE_MAX_AGE_S",
            1.0,
        )
        if (
            not math.isfinite(self._initial_pose_sync_state_max_age_s)
            or self._initial_pose_sync_state_max_age_s <= 0.0
        ):
            logger.warning(
                "INITIAL_POSE_SYNC_STATE_MAX_AGE_S must be positive and finite; "
                "using 1.0"
            )
            self._initial_pose_sync_state_max_age_s = 1.0
        self._initial_pose_sync_max_velocity_rad_s = _float_env(
            "INITIAL_POSE_SYNC_MAX_VELOCITY_RAD_S",
            0.25,
        )
        if (
            not math.isfinite(self._initial_pose_sync_max_velocity_rad_s)
            or self._initial_pose_sync_max_velocity_rad_s <= 0.0
        ):
            logger.warning(
                "INITIAL_POSE_SYNC_MAX_VELOCITY_RAD_S must be positive and finite; "
                "using 0.25"
            )
            self._initial_pose_sync_max_velocity_rad_s = 0.25
        self._closed = False

        self._init_subscriptions()
        if self._enable_command_publishers:
            self._init_command_publishers()
            if self._cmd_vel_linear_deadband or self._cmd_vel_angular_deadband:
                logger.info(
                    "cmd_vel deadband enabled: linear=%s angular=%s",
                    self._cmd_vel_linear_deadband,
                    self._cmd_vel_angular_deadband,
                )
        if self._enable_preview_publisher:
            self._init_preview_publisher()
        logger.info(f"RobotClient initialized: {robot_type} "
                     f"({len(self._config.get('cameras', {}))} cameras, "
                     f"{len(self._config.get('joint_groups', {}))} joint groups)")

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #

    def _init_subscriptions(self):
        """Subscribe to all configured topics.

        Joint groups carrying a ``parent`` field have no physical topic of
        their own — they're synthetic per-modality views over a sibling
        group's data. ``_update_joint`` propagates from parent → children
        by name-based slicing inside the callback.
        """
        # Cameras
        for cam_name, cam_cfg in self._config.get("cameras", {}).items():
            sub = ROS2Subscriber(
                topic=cam_cfg["topic"],
                msg_type=cam_cfg["msg_type"],
                callback=lambda msg, name=cam_name: self._update_image(name, msg),
            )
            self._subscribers.append(sub)
            logger.debug(f"Subscribed camera: {cam_name} -> {cam_cfg['topic']}")

        # Index parent → list of child group names so the upper-body
        # callback knows which slices to populate per message.
        self._joint_children: dict[str, list[str]] = {}
        for child_name, child_cfg in self._config.get("joint_groups", {}).items():
            parent = child_cfg.get("parent")
            if parent:
                self._joint_children.setdefault(parent, []).append(child_name)

        # Joint groups — only those with their own physical topic.
        for group_name, group_cfg in self._config.get("joint_groups", {}).items():
            if group_cfg.get("parent"):
                logger.debug(
                    f"Skipped joint subscription: {group_name} "
                    f"(synthetic view of {group_cfg['parent']})"
                )
                continue
            sub = ROS2Subscriber(
                topic=group_cfg["topic"],
                msg_type=group_cfg["msg_type"],
                callback=lambda msg, name=group_name: self._update_joint(name, msg),
            )
            self._subscribers.append(sub)
            logger.debug(f"Subscribed joint: {group_name} -> {group_cfg['topic']}")

        # Additional sensors. ``sensor_cfg`` may carry an optional
        # ``type_hash`` override — escape hatch for messages where
        # zenoh_ros2_sdk's hash computation needs to be pinned to a known
        # wire hash. Default is auto-compute via the SDK.
        for sensor_name, sensor_cfg in self._config.get("sensors", {}).items():
            sub_kwargs = dict(
                topic=sensor_cfg["topic"],
                msg_type=sensor_cfg["msg_type"],
                callback=lambda msg, name=sensor_name: self._update_sensor(name, msg),
            )
            if sensor_cfg.get("type_hash"):
                sub_kwargs["type_hash"] = sensor_cfg["type_hash"]
            sub = ROS2Subscriber(**sub_kwargs)
            self._subscribers.append(sub)
            logger.debug(f"Subscribed sensor: {sensor_name} -> {sensor_cfg['topic']}")

    def _init_command_publishers(self):
        """Create publishers for configured action topics."""
        common = {
            "router_ip": self._router_ip,
            "router_port": self._router_port,
        }
        if self._domain_id is not None:
            common["domain_id"] = self._domain_id

        for action_key in self._action_keys:
            cfg = self._action_groups[action_key]
            publisher_key = f"leader_{action_key}"
            self._command_msg_types[publisher_key] = cfg["msg_type"]
            self._command_joint_names[publisher_key] = list(cfg.get("joint_names", []))
            self._command_publishers[publisher_key] = ROS2Publisher(
                topic=cfg["topic"],
                msg_type=cfg["msg_type"],
                **common,
            )
            logger.debug(
                "Command publisher: %s -> %s (%s)",
                publisher_key,
                cfg["topic"],
                cfg["msg_type"],
            )

    def _init_preview_publisher(self):
        """Create a unified trajectory preview publisher for the 3D viewer."""
        common = {
            "router_ip": self._router_ip,
            "router_port": self._router_port,
        }
        if self._domain_id is not None:
            common["domain_id"] = self._domain_id
        self._preview_publisher = ROS2Publisher(
            topic="/inference/trajectory_preview",
            msg_type="trajectory_msgs/msg/JointTrajectory",
            **common,
        )
        logger.debug("Action preview publisher: /inference/trajectory_preview")

    # ------------------------------------------------------------------ #
    # Callback handlers
    # ------------------------------------------------------------------ #

    def _update_image(self, cam_name: str, msg):
        """CompressedImage -> BGR numpy array."""
        try:
            if self._defer_image_decoding:
                # Keep only the latest immutable frame. Decode on observation
                # reads, not on every camera callback during GPU inference.
                frame = (bytes(msg.data), time.time())
                with self._lock:
                    self._compressed_images[cam_name] = frame
                return
            data = msg.data
            if isinstance(data, (list, tuple)):
                data = bytes(data)
            buf = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None:
                with self._lock:
                    self._images[cam_name] = img
                    self._image_timestamps[cam_name] = time.time()
        except Exception as e:
            logger.warning(f"Failed to decode image from {cam_name}: {e}")

    def _decode_pending_images(self, camera_names=None):
        """Decode a latest-frame snapshot, preserving its receive timestamp."""
        if not getattr(self, "_defer_image_decoding", False):
            return
        # Readers serialize independently of callbacks: new frames can arrive
        # during decoding without blocking joint feedback or replacing the
        # timestamp of the frame actually decoded.
        with self._image_decode_lock:
            with self._lock:
                names = list(self._compressed_images) if camera_names is None else camera_names
                pending = {
                    name: self._compressed_images.pop(name)
                    for name in names if name in self._compressed_images
                }
            for name, (data, received_at) in pending.items():
                try:
                    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        raise ValueError("invalid compressed image")
                except Exception as error:
                    # Never reuse an older valid image under a newer, invalid
                    # frame's timestamp. Observation reads fail closed.
                    with self._lock:
                        self._images.pop(name, None)
                        self._image_timestamps.pop(name, None)
                    raise RuntimeError(f"Failed to decode image from {name}: {error}") from error
                with self._lock:
                    self._images[name] = img
                    self._image_timestamps[name] = received_at

    def _update_joint(self, group_name: str, msg):
        """JointState -> np.ndarray(float32).

        Stores the full vector under ``group_name``. If the group has
        synthetic children (other yaml groups with ``parent: <group_name>``),
        slice each child's positions out of the message by joint name and
        store the slice under the child's group name too — so callers
        like ``get_joint_positions("follower_arm_left")`` see the same
        per-modality surface as before the upper-body collapse.
        """
        try:
            msg_names = list(msg.name) if hasattr(msg, 'name') else []
            position = list(msg.position) if hasattr(msg.position, '__iter__') else []
            velocity = list(msg.velocity) if hasattr(msg.velocity, '__iter__') else []
            effort = list(msg.effort) if hasattr(msg.effort, '__iter__') else []
            now = time.time()
            received_monotonic = time.monotonic()
            with self._lock:
                if position:
                    self._joint_positions[group_name] = np.array(position, dtype=np.float32)
                    if msg_names:
                        self._joint_positions_by_name.update(
                            {
                                name: float(value)
                                for name, value in zip(msg_names, position)
                            }
                        )
                        self._joint_position_timestamps_by_name.update(
                            {
                                name: received_monotonic
                                for name, _value in zip(msg_names, position)
                            }
                        )
                if velocity:
                    self._joint_velocities[group_name] = np.array(velocity, dtype=np.float32)
                if effort:
                    self._joint_efforts[group_name] = np.array(effort, dtype=np.float32)
                self._joint_timestamps[group_name] = now

                # Propagate to synthetic child views.
                children = getattr(self, "_joint_children", {}).get(group_name, [])
                if children and msg_names:
                    name_to_idx = {n: i for i, n in enumerate(msg_names)}
                    for child in children:
                        child_cfg = self._config["joint_groups"].get(child, {})
                        wanted = child_cfg.get("joint_names", [])
                        try:
                            indices = [name_to_idx[n] for n in wanted]
                        except KeyError as missing:
                            # First few callbacks may race ahead of full
                            # name list — skip this child until the parent
                            # message carries every joint we expect.
                            logger.debug(
                                f"{child}: joint {missing} missing from "
                                f"{group_name} message"
                            )
                            continue
                        if position:
                            self._joint_positions[child] = np.array(
                                [position[i] for i in indices], dtype=np.float32
                            )
                        if velocity and len(velocity) == len(msg_names):
                            self._joint_velocities[child] = np.array(
                                [velocity[i] for i in indices], dtype=np.float32
                            )
                        if effort and len(effort) == len(msg_names):
                            self._joint_efforts[child] = np.array(
                                [effort[i] for i in indices], dtype=np.float32
                            )
                        self._joint_timestamps[child] = now
        except Exception as e:
            logger.warning(f"Failed to parse joint from {group_name}: {e}")

    def _update_sensor(self, sensor_name: str, msg):
        """Parse sensor messages (Odometry, Twist, etc.)."""
        try:
            data = {}
            if sensor_name == "odom":
                pos = msg.pose.pose.position
                ori = msg.pose.pose.orientation
                lin = msg.twist.twist.linear
                ang = msg.twist.twist.angular
                data = {
                    "position": np.array([pos.x, pos.y, pos.z], dtype=np.float32),
                    "orientation": np.array([ori.x, ori.y, ori.z, ori.w], dtype=np.float32),
                    "linear_velocity": np.array([lin.x, lin.y, lin.z], dtype=np.float32),
                    "angular_velocity": np.array([ang.x, ang.y, ang.z], dtype=np.float32),
                }
            elif sensor_name == "cmd_vel":
                data = {
                    "linear": np.array([msg.linear.x, msg.linear.y, msg.linear.z], dtype=np.float32),
                    "angular": np.array([msg.angular.x, msg.angular.y, msg.angular.z], dtype=np.float32),
                }
            else:
                data = {"raw": str(msg)}

            with self._lock:
                self._sensors[sensor_name] = data
                self._sensor_timestamps[sensor_name] = time.time()
        except Exception as e:
            logger.warning(f"Failed to parse sensor {sensor_name}: {e}")

    # ------------------------------------------------------------------ #
    # Image API
    # ------------------------------------------------------------------ #

    @property
    def camera_names(self) -> list[str]:
        return list(self._config.get("cameras", {}).keys())

    def get_images(
        self,
        resize: Optional[tuple[int, int]] = None,
        format: str = "bgr",
        camera_names: Optional[list[str]] = None,
    ) -> dict[str, np.ndarray]:
        """Get all camera images.

        Args:
            resize: Optional (width, height) tuple. None = original size.
            format: "bgr" (default) or "rgb".
            camera_names: Only read these cameras; None reads every camera.
        """
        self._decode_pending_images(camera_names)
        with self._lock:
            result = {
                k: v for k, v in self._images.items()
                if camera_names is None or k in camera_names
            }
        if not resize and format != "rgb":
            result = {k: v.copy() for k, v in result.items()}
        if resize:
            result = {k: cv2.resize(v, resize) for k, v in result.items()}
        if format == "rgb":
            result = {k: cv2.cvtColor(v, cv2.COLOR_BGR2RGB) for k, v in result.items()}
        return result

    def get_image(
        self,
        camera_name: str,
        resize: Optional[tuple[int, int]] = None,
        format: str = "bgr",
    ) -> Optional[np.ndarray]:
        """Get single camera image."""
        self._decode_pending_images([camera_name])
        with self._lock:
            img = self._images.get(camera_name)
            if img is None:
                return None
            img = img.copy()
        if resize:
            img = cv2.resize(img, resize)
        if format == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def is_image_ready(self, camera_name: str) -> bool:
        self._decode_pending_images([camera_name])
        with self._lock:
            return camera_name in self._images

    def get_image_timestamp(self, camera_name: str) -> Optional[float]:
        self._decode_pending_images([camera_name])
        with self._lock:
            return self._image_timestamps.get(camera_name)

    # ------------------------------------------------------------------ #
    # Joint API
    # ------------------------------------------------------------------ #

    @property
    def joint_group_names(self) -> list[str]:
        return list(self._config.get("joint_groups", {}).keys())

    @property
    def total_dof(self) -> int:
        return self._config.get("total_dof", 0)

    def get_joint_names(self, group_name: str) -> list[str]:
        cfg = self._config.get("joint_groups", {}).get(group_name, {})
        return cfg.get("joint_names", [])

    def get_dof(self, group_name: str) -> int:
        cfg = self._config.get("joint_groups", {}).get(group_name, {})
        return cfg.get("dof", 0)

    def get_joint_positions(
        self, group: Optional[str] = None
    ) -> Union[dict[str, np.ndarray], np.ndarray]:
        """Get joint positions. Returns dict if no group, or np.ndarray for specific group."""
        with self._lock:
            if group:
                arr = self._joint_positions.get(group)
                return arr.copy() if arr is not None else np.array([], dtype=np.float32)
            return {k: v.copy() for k, v in self._joint_positions.items()}

    def get_joint_velocities(
        self, group: Optional[str] = None
    ) -> Union[dict[str, np.ndarray], np.ndarray]:
        with self._lock:
            if group:
                arr = self._joint_velocities.get(group)
                return arr.copy() if arr is not None else np.array([], dtype=np.float32)
            return {k: v.copy() for k, v in self._joint_velocities.items()}

    def get_joint_efforts(
        self, group: Optional[str] = None
    ) -> Union[dict[str, np.ndarray], np.ndarray]:
        with self._lock:
            if group:
                arr = self._joint_efforts.get(group)
                return arr.copy() if arr is not None else np.array([], dtype=np.float32)
            return {k: v.copy() for k, v in self._joint_efforts.items()}

    def is_joint_ready(self, group_name: str) -> bool:
        with self._lock:
            return group_name in self._joint_positions

    def get_joint_timestamp(self, group_name: str) -> Optional[float]:
        with self._lock:
            return self._joint_timestamps.get(group_name)

    # ------------------------------------------------------------------ #
    # Sensor API
    # ------------------------------------------------------------------ #

    def get_odom(self) -> Optional[dict]:
        with self._lock:
            return self._sensors.get("odom")

    def is_sensor_ready(self, sensor_name: str) -> bool:
        with self._lock:
            return sensor_name in self._sensors

    def validate_observation_freshness(
        self,
        max_age_s: float,
        *,
        now_s: Optional[float] = None,
        camera_names: Optional[list[str]] = None,
    ) -> None:
        """Fail unless every configured policy observation is present and fresh.

        The callback timestamps in this client use ``time.time()``, so callers
        that supply ``now_s`` must use the same wall-clock domain.  This method
        deliberately validates freshness only; physical joint/action limits
        remain the responsibility of the robot controller and its safety
        configuration.

        Args:
            max_age_s: Maximum permitted age, in seconds, for each observation.
            now_s: Optional wall-clock timestamp used for deterministic checks.
            camera_names: Model input cameras; None checks all configured cameras.

        Raises:
            ValueError: If the freshness threshold or current time is invalid.
            RuntimeError: If a configured camera, joint group, or odometry
                observation is missing, has an invalid timestamp, or is stale.
        """
        self._decode_pending_images(camera_names)
        with self._lock:
            self._validate_observation_freshness_locked(
                max_age_s, now_s=now_s, camera_names=camera_names,
            )

    def get_fresh_observation(
        self, max_age_s: float, *, camera_names: Optional[list[str]] = None,
        format: str = "rgb",
    ) -> dict:
        """Decode once and return the exact camera/joint snapshot validated.

        Image callbacks replace arrays rather than mutate them. Keep references
        under the state lock, then convert/copy outside it so joint callbacks
        never wait for full-resolution image copies. A newer compressed frame
        arriving during this read remains pending for the next observation.
        """
        if format not in {"rgb", "bgr"}:
            raise ValueError("format must be 'rgb' or 'bgr'")
        self._decode_pending_images(camera_names)
        with self._lock:
            self._validate_observation_freshness_locked(
                max_age_s, camera_names=camera_names,
            )
            images = {
                k: v for k, v in self._images.items()
                if camera_names is None or k in camera_names
            }
            joints = {k: v.copy() for k, v in self._joint_positions.items()}
        if format == "rgb":
            images = {k: cv2.cvtColor(v, cv2.COLOR_BGR2RGB) for k, v in images.items()}
        else:
            images = {k: v.copy() for k, v in images.items()}
        return {"images": images, "joint_positions": joints}

    def _validate_observation_freshness_locked(
        self, max_age_s: float, *, now_s: Optional[float] = None,
        camera_names: Optional[list[str]] = None,
    ) -> None:
        """Validate the already-decoded state while the caller holds _lock."""
        try:
            max_age = float(max_age_s)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_age_s must be a finite non-negative number") from exc
        if not np.isfinite(max_age) or max_age < 0.0:
            raise ValueError("max_age_s must be a finite non-negative number")

        now = None
        if now_s is not None:
            try:
                now = float(now_s)
            except (TypeError, ValueError) as exc:
                raise ValueError("now_s must be a finite wall-clock timestamp") from exc
            if not np.isfinite(now):
                raise ValueError("now_s must be a finite wall-clock timestamp")

        failures: list[str] = []

        def check_timestamp(kind: str, name: str, timestamp) -> None:
            if timestamp is None:
                failures.append(f"missing timestamp for {kind}:{name}")
                return
            try:
                sample_time = float(timestamp)
            except (TypeError, ValueError):
                failures.append(f"invalid timestamp for {kind}:{name}")
                return
            if not np.isfinite(sample_time):
                failures.append(f"invalid timestamp for {kind}:{name}")
                return
            age = now - sample_time
            if age < 0.0:
                failures.append(
                    f"future timestamp for {kind}:{name} ({-age:.3f}s ahead)"
                )
            elif age > max_age:
                failures.append(f"stale {kind}:{name} ({age:.3f}s old)")

        # Decode may release the GIL while callbacks store newer sensor
        # samples. Choose the reference time only after decoding and under
        # the same lock that freezes the timestamps being checked.
        if now is None:
            now = time.time()
        for camera_name in (
            self._config.get("cameras", {}) if camera_names is None else camera_names
        ):
            if camera_name not in self._images:
                failures.append(f"missing camera:{camera_name}")
                continue
            check_timestamp(
                "camera",
                camera_name,
                self._image_timestamps.get(camera_name),
            )

        for group_name in self._config.get("joint_groups", {}):
            if group_name not in self._joint_positions:
                failures.append(f"missing joint:{group_name}")
                continue
            check_timestamp(
                "joint",
                group_name,
                self._joint_timestamps.get(group_name),
            )

        # Odometry is the state sensor used by the mobile action contract.
        # Do not make unrelated optional sensors a real-robot gate here.
        if "odom" in self._config.get("sensors", {}):
            if "odom" not in self._sensors:
                failures.append("missing odom")
            else:
                check_timestamp("sensor", "odom", self._sensor_timestamps.get("odom"))

        if failures:
            detail = "; ".join(failures)
            raise RuntimeError(
                "Observation freshness validation failed "
                f"(max_age_s={max_age:.3f}): {detail}"
            )

    # ------------------------------------------------------------------ #
    # Command API
    # ------------------------------------------------------------------ #

    @property
    def action_keys(self) -> list[str]:
        return list(self._action_keys)

    def get_action_joint_limits(self, action_keys: list[str]) -> list[dict]:
        """Return the selected flat action layout and URDF bounds, without publishing."""
        joints = {joint.attrib['name']: joint for joint in ET.parse(self._urdf_path).getroot().findall('joint')}
        result = []
        for key in action_keys:
            cfg = self._action_groups[self._resolve_action_key(key)]
            if cfg['msg_type'] == 'geometry_msgs/msg/Twist':
                result.extend([{'name': '', 'lower': -math.inf, 'upper': math.inf, 'velocity': math.inf}] * 3)
                continue
            for name in cfg['joint_names']:
                joint = joints.get(name)
                limit = joint.find('limit') if joint is not None else None
                if limit is None:
                    raise ValueError(f'URDF joint limit missing for {name}')
                result.append({'name': name, 'lower': float(limit.get('lower', '-inf')),
                               'upper': float(limit.get('upper', 'inf')),
                               'velocity': float(limit.get('velocity', 'inf'))})
        return result

    def get_current_action_positions(self, action_keys: list[str]) -> np.ndarray:
        """Fresh joint feedback in action order; velocity modalities are zeroed."""
        segments = iter(self._build_current_position_segments(action_keys))
        values = []
        for key in action_keys:
            cfg = self._action_groups[self._resolve_action_key(key)]
            if cfg['msg_type'] == 'geometry_msgs/msg/Twist':
                values.extend([0.0] * 3)
            else:
                values.extend(next(segments)[2])
        return np.asarray(values, dtype=np.float64)

    def publish_action(self, action: np.ndarray, action_keys: Optional[list[str]] = None) -> None:
        """Publish one flat action vector to the robot command topics.

        Main process control loops use this method. Engine process instances keep
        ``enable_command_publishers=False`` and remain read-only.

        The complete action contract is validated before the first ROS message
        is published.  This prevents a malformed vector or unavailable modality
        from partially commanding the robot.
        """
        plan = self._build_action_segments(action, action_keys)
        for msg_type, publisher, joint_names, segment in plan:
            if msg_type == "geometry_msgs/msg/Twist":
                self._publish_twist(publisher, segment)
            else:
                self._publish_joint_trajectory(
                    publisher,
                    joint_names,
                    segment,
                )

    def publish_initial_pose_sync(
        self,
        action: np.ndarray,
        action_keys: Optional[list[str]] = None,
        minimum_duration_s: float = 5.0,
        maximum_duration_s: float = 60.0,
    ) -> float:
        """Publish one initial target using a distance-limited duration.

        The configured duration is a minimum. The transition is extended when
        any position joint would otherwise exceed the configured synchronization
        velocity. The complete action and a fresh current-position snapshot are
        validated before any command is published.

        Returns the effective trajectory duration in seconds.
        """
        minimum_duration = float(minimum_duration_s)
        maximum_duration = float(maximum_duration_s)
        if not math.isfinite(minimum_duration) or minimum_duration <= 0.0:
            raise ValueError("minimum_duration_s must be positive and finite")
        if not math.isfinite(maximum_duration) or maximum_duration <= 0.0:
            raise ValueError("maximum_duration_s must be positive and finite")
        if minimum_duration > maximum_duration:
            raise ValueError("minimum_duration_s must not exceed maximum_duration_s")

        segments = self._build_action_segments(action, action_keys)
        hold_segments = self._build_current_position_segments(action_keys)
        if not hold_segments:
            raise ValueError("initial pose sync requires a position action group")

        current_by_publisher = {
            id(publisher): values
            for publisher, _joint_names, values in hold_segments
        }
        max_delta = 0.0
        for msg_type, publisher, _joint_names, target in segments:
            if msg_type == "geometry_msgs/msg/Twist":
                continue
            current = current_by_publisher.get(id(publisher))
            if current is None or current.shape != target.shape:
                raise RuntimeError("current joint state does not match action target")
            max_delta = max(
                max_delta,
                float(np.max(np.abs(target - current), initial=0.0)),
            )

        velocity_limit = self._initial_pose_sync_max_velocity_rad_s
        required_duration = max_delta / velocity_limit
        effective_duration = max(minimum_duration, required_duration)
        if effective_duration > maximum_duration:
            raise RuntimeError(
                "initial pose sync requires "
                f"{effective_duration:.3f}s for max joint delta {max_delta:.3f}rad "
                f"at {velocity_limit:.3f}rad/s, exceeding the "
                f"{maximum_duration:.3f}s safety limit"
            )

        try:
            for msg_type, publisher, _joint_names, _target in segments:
                if msg_type == "geometry_msgs/msg/Twist":
                    self._publish_twist(publisher, np.zeros(3, dtype=np.float64))
            for msg_type, publisher, joint_names, target in segments:
                if msg_type != "geometry_msgs/msg/Twist":
                    self._publish_joint_trajectory(
                        publisher,
                        joint_names,
                        target,
                        time_from_start_s=effective_duration,
                    )
        except Exception:
            try:
                self._publish_position_segments(hold_segments, duration_s=0.1)
                self.publish_idle_action(action_keys)
            except Exception as hold_error:
                logger.error(
                    "failed to hold current pose after initial sync publish error: %s",
                    hold_error,
                )
            raise
        return effective_duration

    def build_policy_handoff_ramp(
        self,
        action: np.ndarray,
        action_keys: Optional[list[str]] = None,
        sample_hz: float = 15.0,
        maximum_duration_s: float = 60.0,
    ) -> tuple[np.ndarray, float]:
        """Build a current-feedback-to-policy ramp for a streaming handoff.

        A normal policy command is a zero-duration trajectory.  That is safe
        only when its first waypoint is already continuous with the robot's
        held pose.  Lifecycle pause deliberately clears the action processor,
        so use a fresh joint snapshot as the first sample and insert enough
        source-rate waypoints to respect the same velocity bound as initial
        pose synchronization.

        Velocity-like modalities start from zero.  Position modalities start
        from fresh controller feedback.  The returned ramp includes both the
        current-state anchor and the requested policy target.
        """
        rate_hz = float(sample_hz)
        maximum_duration = float(maximum_duration_s)
        if not math.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError("sample_hz must be positive and finite")
        if not math.isfinite(maximum_duration) or maximum_duration <= 0.0:
            raise ValueError("maximum_duration_s must be positive and finite")

        segments = self._build_action_segments(action, action_keys)
        hold_segments = self._build_current_position_segments(action_keys)
        current_by_publisher = {
            id(publisher): values
            for publisher, _joint_names, values in hold_segments
        }

        start_parts: list[np.ndarray] = []
        target_parts: list[np.ndarray] = []
        max_position_delta = 0.0
        for msg_type, publisher, _joint_names, target in segments:
            target_values = np.asarray(target, dtype=np.float64).reshape(-1)
            if msg_type == "geometry_msgs/msg/Twist":
                start_values = np.zeros_like(target_values)
            else:
                current = current_by_publisher.get(id(publisher))
                if current is None or current.shape != target_values.shape:
                    raise RuntimeError(
                        "current joint state does not match policy handoff target"
                    )
                start_values = np.asarray(current, dtype=np.float64).reshape(-1)
                max_position_delta = max(
                    max_position_delta,
                    float(
                        np.max(
                            np.abs(target_values - start_values),
                            initial=0.0,
                        )
                    ),
                )
            start_parts.append(start_values.copy())
            target_parts.append(target_values.copy())

        if not start_parts:
            raise ValueError("policy handoff requires at least one action group")
        start = np.concatenate(start_parts)
        target = np.concatenate(target_parts)
        velocity_limit = self._initial_pose_sync_max_velocity_rad_s
        required_duration = max_position_delta / velocity_limit
        if required_duration > maximum_duration:
            raise RuntimeError(
                "policy handoff requires "
                f"{required_duration:.3f}s for max joint delta "
                f"{max_position_delta:.3f}rad at {velocity_limit:.3f}rad/s, "
                f"exceeding the {maximum_duration:.3f}s safety limit"
            )

        interval_count = max(1, int(math.ceil(required_duration * rate_hz)))
        effective_duration = interval_count / rate_hz
        if effective_duration > maximum_duration + 1e-9:
            raise RuntimeError(
                "policy handoff sampling would exceed the configured "
                f"{maximum_duration:.3f}s safety limit"
            )
        ramp = np.linspace(
            start,
            target,
            num=interval_count + 1,
            axis=0,
            dtype=np.float64,
        )
        return ramp, effective_duration

    def publish_current_pose_hold(
        self,
        action_keys: Optional[list[str]] = None,
        duration_s: float = 0.1,
    ) -> None:
        """Replace active position trajectories with the latest joint pose."""
        duration = float(duration_s)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration_s must be positive and finite")
        segments = self._build_current_position_segments(action_keys)
        if not segments:
            raise ValueError("current pose hold requires a position action group")
        self.publish_idle_action(action_keys)
        self._publish_position_segments(segments, duration)

    def _build_action_segments(
        self,
        action: np.ndarray,
        action_keys: Optional[list[str]],
    ) -> list[tuple[str, ROS2Publisher, list[str], np.ndarray]]:
        if not self._command_publishers:
            raise RuntimeError("RobotClient command publishers are not enabled")

        keys = list(self._action_keys if action_keys is None else action_keys)
        if not keys:
            raise ValueError("action_keys must select at least one configured action")
        try:
            values = np.asarray(action, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError("action must be a numeric vector") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError("action contains non-finite values")

        layout: list[tuple[str, ROS2Publisher, list[str], int]] = []
        resolved_keys: set[str] = set()
        expected_width = 0
        for action_key in keys:
            if not isinstance(action_key, str) or not action_key:
                raise ValueError(f"invalid action key: {action_key!r}")
            publish_key = self._resolve_action_key(action_key)
            cfg = self._action_groups.get(publish_key)
            if cfg is None:
                raise ValueError(f"unknown action key: {action_key!r}")
            if publish_key in resolved_keys:
                raise ValueError(
                    f"duplicate action key after alias resolution: {action_key!r} "
                    f"resolves to {publish_key!r}"
                )
            resolved_keys.add(publish_key)
            publisher_key = f"leader_{publish_key}"
            publisher = self._command_publishers.get(publisher_key)
            if publisher is None:
                raise RuntimeError(
                    f"command publisher unavailable for action key {publish_key!r}"
                )
            msg_type = cfg.get("msg_type")
            if msg_type == "geometry_msgs/msg/Twist":
                joint_names: list[str] = []
                width = 3
            elif msg_type == "trajectory_msgs/msg/JointTrajectory":
                configured_names = list(cfg.get("joint_names", []))
                joint_names = list(self._command_joint_names.get(publisher_key, []))
                if not configured_names:
                    raise RuntimeError(
                        f"action key {publish_key!r} has no configured joint names"
                    )
                if joint_names != configured_names:
                    raise RuntimeError(
                        f"command joint contract mismatch for action key {publish_key!r}: "
                        f"configured={configured_names!r}, publisher={joint_names!r}"
                    )
                width = len(joint_names)
            else:
                raise RuntimeError(
                    f"unsupported command message type for action key "
                    f"{publish_key!r}: {msg_type!r}"
                )
            layout.append((msg_type, publisher, joint_names, width))
            expected_width += width

        if values.size != expected_width:
            raise ValueError(
                "action width mismatch: "
                f"received {values.size}, expected {expected_width} for keys {keys!r}"
            )

        segments = []
        offset = 0
        for msg_type, publisher, joint_names, width in layout:
            segment = values[offset:offset + width].copy()
            offset += width
            segments.append((msg_type, publisher, joint_names, segment))
        return segments

    def _build_current_position_segments(
        self,
        action_keys: Optional[list[str]],
    ) -> list[tuple[ROS2Publisher, list[str], np.ndarray]]:
        keys = list(self._action_keys if action_keys is None else action_keys)
        planned = []
        missing = []
        stale = []
        now = time.monotonic()
        with self._lock:
            positions_by_name = dict(self._joint_positions_by_name)
            timestamps_by_name = dict(self._joint_position_timestamps_by_name)
            max_age_s = self._initial_pose_sync_state_max_age_s
        for action_key in keys:
            publish_key = self._resolve_action_key(action_key)
            cfg = self._action_groups.get(publish_key)
            if cfg is None:
                raise ValueError(f"unknown action key: {action_key!r}")
            if cfg.get("msg_type") == "geometry_msgs/msg/Twist":
                continue
            publisher_key = f"leader_{publish_key}"
            publisher = self._command_publishers.get(publisher_key)
            if publisher is None:
                raise RuntimeError(
                    f"command publisher unavailable for action key {publish_key!r}"
                )
            joint_names = list(self._command_joint_names.get(publisher_key, []))
            group_missing = [
                name
                for name in joint_names
                if name not in positions_by_name or name not in timestamps_by_name
            ]
            missing.extend(group_missing)
            if group_missing:
                continue
            group_stale = [
                (name, max(0.0, now - timestamps_by_name[name]))
                for name in joint_names
                if max(0.0, now - timestamps_by_name[name]) > max_age_s
            ]
            stale.extend(group_stale)
            if group_stale:
                continue
            values = np.asarray(
                [positions_by_name[name] for name in joint_names],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(values)):
                raise RuntimeError("current joint state contains non-finite values")
            planned.append((publisher, joint_names, values))
        if missing:
            missing_names = ", ".join(sorted(set(missing)))
            raise RuntimeError(f"current joint state unavailable: {missing_names}")
        if stale:
            stale_by_name = {name: age for name, age in stale}
            stale_details = ", ".join(
                f"{name}={age:.3f}s"
                for name, age in sorted(stale_by_name.items())
            )
            raise RuntimeError(
                "current joint state stale: "
                f"{stale_details} (max {max_age_s:.3f}s)"
            )
        return planned

    def _publish_position_segments(
        self,
        segments: list[tuple[ROS2Publisher, list[str], np.ndarray]],
        duration_s: float,
    ) -> None:
        for publisher, joint_names, values in segments:
            self._publish_joint_trajectory(
                publisher,
                joint_names,
                values,
                time_from_start_s=duration_s,
            )

    def publish_idle_action(self, action_keys: Optional[list[str]] = None) -> None:
        """Publish safe idle commands for velocity-like action topics.

        Position trajectory controllers hold their last target when the action
        buffer is empty. Twist command topics do not have that same semantics,
        so publish an explicit zero velocity for any commanded Twist modality.
        """
        if not self._command_publishers:
            raise RuntimeError("RobotClient command publishers are not enabled")

        keys = list(action_keys) if action_keys else self._action_keys
        for action_key in keys:
            publish_key = self._resolve_action_key(action_key)
            cfg = self._action_groups.get(publish_key)
            if cfg is None or cfg["msg_type"] != "geometry_msgs/msg/Twist":
                continue
            publisher = self._command_publishers.get(f"leader_{publish_key}")
            if publisher is None:
                continue
            self._publish_twist(publisher, np.zeros(3, dtype=np.float64))

    def build_action_preview(
        self,
        action: np.ndarray,
        action_keys: Optional[list[str]] = None,
    ) -> tuple[list[str], np.ndarray]:
        """Build a single joint trajectory point for preview-only consumers."""
        keys = list(action_keys) if action_keys else self._action_keys
        values = np.asarray(action, dtype=np.float64).reshape(-1)
        joint_names: list[str] = []
        positions: list[float] = []
        offset = 0
        for action_key in keys:
            publish_key = self._resolve_action_key(action_key)
            cfg = self._action_groups.get(publish_key)
            if cfg is None:
                continue
            msg_type = cfg["msg_type"]
            width = 3 if msg_type == "geometry_msgs/msg/Twist" else len(cfg["joint_names"])
            segment = values[offset:offset + width]
            offset += width
            if msg_type == "geometry_msgs/msg/Twist":
                continue
            names = list(cfg.get("joint_names", []))
            joint_names.extend(names)
            positions.extend(float(v) for v in segment[:len(names)])
        return joint_names, np.asarray(positions, dtype=np.float64)

    def publish_action_preview(
        self,
        action: np.ndarray,
        action_keys: Optional[list[str]] = None,
    ) -> None:
        """Publish preview-only action data for the 3D viewer."""
        if self._preview_publisher is None:
            return
        joint_names, positions = self.build_action_preview(action, action_keys)
        if not joint_names or len(joint_names) != len(positions):
            return
        self._publish_joint_trajectory(self._preview_publisher, joint_names, positions)

    def _resolve_action_key(self, action_key: str) -> str:
        if action_key in self._action_groups:
            return action_key
        if action_key == "odometry" and "mobile" in self._action_groups:
            return "mobile"
        return action_key

    def _publish_twist(self, publisher: ROS2Publisher, values: np.ndarray) -> None:
        Vector3 = get_message_class("geometry_msgs/msg/Vector3")
        linear_x = float(values[0]) if len(values) > 0 else 0.0
        linear_y = float(values[1]) if len(values) > 1 else 0.0
        angular_z = float(values[2]) if len(values) > 2 else 0.0
        filtered_linear_x = _deadband(linear_x, self._cmd_vel_linear_deadband)
        filtered_linear_y = _deadband(linear_y, self._cmd_vel_linear_deadband)
        filtered_angular_z = _deadband(angular_z, self._cmd_vel_angular_deadband)

        linear = Vector3(
            x=filtered_linear_x,
            y=filtered_linear_y,
            z=0.0,
        )
        angular = Vector3(
            x=0.0,
            y=0.0,
            z=filtered_angular_z,
        )
        publisher.publish(linear=linear, angular=angular)

    def _publish_joint_trajectory(
        self,
        publisher: ROS2Publisher,
        joint_names: list[str],
        values: np.ndarray,
        time_from_start_s: float = 0.0,
    ) -> None:
        Header = get_message_class("std_msgs/msg/Header")
        Time = get_message_class("builtin_interfaces/msg/Time")
        Duration = get_message_class("builtin_interfaces/msg/Duration")
        JointTrajectoryPoint = get_message_class(
            "trajectory_msgs/msg/JointTrajectoryPoint"
        )
        duration_s = float(time_from_start_s)
        if not math.isfinite(duration_s) or duration_s < 0.0:
            raise ValueError("time_from_start_s must be finite and non-negative")
        duration_sec = int(math.floor(duration_s))
        duration_nanosec = int(round((duration_s - duration_sec) * 1_000_000_000))
        if duration_nanosec >= 1_000_000_000:
            duration_sec += 1
            duration_nanosec -= 1_000_000_000
        point = JointTrajectoryPoint(
            positions=np.asarray(values, dtype=np.float64),
            velocities=np.zeros(0, dtype=np.float64),
            accelerations=np.zeros(0, dtype=np.float64),
            effort=np.zeros(0, dtype=np.float64),
            time_from_start=Duration(sec=duration_sec, nanosec=duration_nanosec),
        )
        publisher.publish(
            header=Header(stamp=Time(sec=0, nanosec=0), frame_id=""),
            joint_names=list(joint_names),
            points=[point],
        )

    # ------------------------------------------------------------------ #
    # Task instruction
    # ------------------------------------------------------------------ #

    def set_task_instruction(self, instruction: str):
        self._task_instruction = instruction

    @property
    def task_instruction(self) -> str:
        return self._task_instruction

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #

    def get_observation(
        self,
        resize: Optional[tuple[int, int]] = None,
        format: str = "bgr",
    ) -> Optional[dict]:
        """Get full observation for inference.

        Returns:
            Dict with images, joint_positions, task_instruction.
            None if sync_check is enabled and data is out of sync.
        """
        if self._sync_check and not self._check_sync():
            return None
        return {
            "images": self.get_images(resize=resize, format=format),
            "joint_positions": self.get_joint_positions(),
            "task_instruction": self._task_instruction,
        }

    def _check_sync(self) -> bool:
        """Check if image and joint timestamps are within threshold."""
        threshold_s = self._sync_threshold_ms / 1000.0
        with self._lock:
            if not self._image_timestamps or not self._joint_timestamps:
                return False
            img_times = list(self._image_timestamps.values())
            jnt_times = list(self._joint_timestamps.values())

        latest_img = max(img_times) if img_times else 0
        latest_jnt = max(jnt_times) if jnt_times else 0
        return abs(latest_img - latest_jnt) < threshold_s

    # ------------------------------------------------------------------ #
    # Readiness / waiting
    # ------------------------------------------------------------------ #

    def wait_for_ready(self, timeout: float = 10.0) -> bool:
        """Wait until at least one frame from all sensors is received."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._all_ready():
                logger.info("All sensors ready")
                return True
            time.sleep(0.1)
        # Log what's missing
        missing = self._get_missing()
        logger.warning(f"Timeout waiting for sensors. Missing: {missing}")
        return False

    def wait_for_image(self, camera_name: str, timeout: float = 5.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.is_image_ready(camera_name):
                return True
            time.sleep(0.1)
        return False

    def wait_for_joint(self, group_name: str, timeout: float = 5.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.is_joint_ready(group_name):
                return True
            time.sleep(0.1)
        return False

    def _all_ready(self) -> bool:
        self._decode_pending_images()
        with self._lock:
            for cam in self._config.get("cameras", {}):
                if cam not in self._images:
                    return False
            for group in self._config.get("joint_groups", {}):
                if group not in self._joint_positions:
                    return False
            return True

    def _get_missing(self) -> list[str]:
        missing = []
        with self._lock:
            for cam in self._config.get("cameras", {}):
                if cam not in self._images:
                    missing.append(f"camera:{cam}")
            for group in self._config.get("joint_groups", {}):
                if group not in self._joint_positions:
                    missing.append(f"joint:{group}")
        return missing

    # ------------------------------------------------------------------ #
    # Info / diagnostics
    # ------------------------------------------------------------------ #

    def get_status(self) -> dict:
        """Get current status of all subscriptions."""
        self._decode_pending_images()
        with self._lock:
            return {
                "robot_type": self._robot_type,
                "cameras": {
                    name: {
                        "ready": name in self._images,
                        "shape": self._images[name].shape if name in self._images else None,
                        "timestamp": self._image_timestamps.get(name),
                    }
                    for name in self._config.get("cameras", {})
                },
                "joint_groups": {
                    name: {
                        "ready": name in self._joint_positions,
                        "dof": len(self._joint_positions[name]) if name in self._joint_positions else 0,
                        "timestamp": self._joint_timestamps.get(name),
                    }
                    for name in self._config.get("joint_groups", {})
                },
                "sensors": {
                    name: {
                        "ready": name in self._sensors,
                        "timestamp": self._sensor_timestamps.get(name),
                    }
                    for name in self._config.get("sensors", {})
                },
            }

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #

    def close(self):
        """Close all subscriptions and command publishers."""
        if hasattr(self, '_closed') and self._closed:
            return
        self._closed = True
        for sub in self._subscribers:
            try:
                sub.close()
            except Exception as e:
                logger.debug(f"Error closing subscriber: {e}")
        self._subscribers.clear()
        for pub in self._command_publishers.values():
            try:
                pub.close()
            except Exception as e:
                logger.debug(f"Error closing command publisher: {e}")
        self._command_publishers.clear()
        if self._preview_publisher is not None:
            try:
                self._preview_publisher.close()
            except Exception as e:
                logger.debug(f"Error closing preview publisher: {e}")
            self._preview_publisher = None
        logger.info("RobotClient closed")

    def __del__(self):
        self.close()
