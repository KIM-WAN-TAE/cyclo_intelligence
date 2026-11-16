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

import os
import fcntl

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _acquire_instance_lock(path=None):
    domain = os.environ.get('ROS_DOMAIN_ID', '0')
    path = path or f'/tmp/cyclo-orchestrator-domain-{domain}.lock'
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError(
            f'Cyclo bringup is already running in ROS_DOMAIN_ID={domain}. '
            'Use the existing instance; stop it before restarting.') from exc
    os.set_inheritable(fd, False)
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    # Keep this descriptor open in the launch process. Children do not inherit
    # it, and the OS releases the lock when the launch process exits.
    return fd


def _lock_instance_on_launch(context):
    _acquire_instance_lock()
    return []


def generate_launch_description():
    pkg_dir = get_package_share_directory('orchestrator')
    rosbridge_port = _env_int('CYCLO_ROSBRIDGE_PORT', '7090')
    web_video_server_port = _env_int('CYCLO_WEB_VIDEO_SERVER_PORT', '7085')

    # Include orchestrator.launch.py
    orchestrator_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_dir, 'launch', 'orchestrator.launch.py')
        )
    )

    # Rosbridge websocket node
    rosbridge_websocket_node = Node(
        package='rosbridge_server',
        executable='rosbridge_websocket',
        name='rosbridge_websocket',
        output='screen',
        parameters=[{
            'fragment_timeout': 600,
            'max_message_size': 100000000,  # 100MB
            'unregister_timeout': 10.0,
            'default_call_service_timeout': 0.0,
            'call_services_in_new_thread': True,
            'port': rosbridge_port,
        }],
    )

    # Include rosbag_recorder service_bag_recorder node
    rosbag_recorder_node = Node(
        package='rosbag_recorder',
        executable='service_bag_recorder',
        name='service_bag_recorder',
        output='screen'
    )

    # web_video_server node
    web_video_server_node = Node(
        package='web_video_server',
        executable='web_video_server',
        name='web_video_server',
        output='screen',
        respawn=True,
        respawn_delay=2.0,
        parameters=[{'port': web_video_server_port}]
    )

    return LaunchDescription([
        # ROS may load this description repeatedly while inspecting includes.
        # Acquire the lock only when executing, before starting any nodes.
        OpaqueFunction(function=_lock_instance_on_launch),
        orchestrator_launch,
        rosbridge_websocket_node,
        rosbag_recorder_node,
        web_video_server_node
    ])
