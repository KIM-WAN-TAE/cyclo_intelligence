#!/usr/bin/env python3
#
# Copyright 2026 ROBOTIS CO., LTD.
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

import pytest

import orchestrator.bt.bt_nodes_loader as loader_module
from orchestrator.bt.bt_nodes_loader import TreeLoader
from orchestrator.bt.robot_support import blocked_node_types
from orchestrator.bt.robot_support import restrict_catalog
from orchestrator.bt.robot_support import restrict_topic_config
from orchestrator.bt.robot_support import select_action_groups
from orchestrator.bt.robot_support import validate_bt_robot_type


def test_f2_is_a_supported_bt_robot_type():
    assert validate_bt_robot_type('f2') == 'f2'
    assert validate_bt_robot_type('') == 'ffw_sg2_rev1'


def test_unknown_bt_robot_type_is_rejected():
    with pytest.raises(ValueError, match='omy_f3m'):
        validate_bt_robot_type('omy_f3m')


def test_f2_action_groups_are_restricted_to_dual_arms():
    groups = {
        'arm_left': {'topic': '/left'},
        'arm_right': {'topic': '/right'},
        'head': {'topic': '/head'},
        'lift': {'topic': '/lift'},
        'mobile': {'topic': '/cmd_vel'},
    }

    assert select_action_groups('f2', groups) == {
        'arm_left': {'topic': '/left'},
        'arm_right': {'topic': '/right'},
    }


def test_f2_requires_both_arm_action_groups():
    with pytest.raises(ValueError, match='arm_right'):
        select_action_groups('f2', {'arm_left': {'topic': '/left'}})


def test_f2_legacy_topic_config_removes_non_arm_publishers():
    config = {
        'joint_list': [
            'leader_arm_left',
            'leader_arm_right',
            'leader_head',
            'leader_lift',
            'leader_mobile',
        ],
        'joint_topic_list': [
            'follower_upper_body:/joint_states',
            'follower_mobile:/odom',
            'leader_arm_left:/left',
            'leader_arm_right:/right',
            'leader_head:/head',
            'leader_lift:/lift',
            'leader_mobile:/cmd_vel',
        ],
        'joint_topic_type_list': [
            'follower_upper_body:sensor_msgs/msg/JointState',
            'follower_mobile:nav_msgs/msg/Odometry',
            'leader_arm_left:trajectory_msgs/msg/JointTrajectory',
            'leader_arm_right:trajectory_msgs/msg/JointTrajectory',
            'leader_head:trajectory_msgs/msg/JointTrajectory',
            'leader_lift:trajectory_msgs/msg/JointTrajectory',
            'leader_mobile:geometry_msgs/msg/Twist',
        ],
        'topic_map': {
            'follower_upper_body': '/joint_states',
            'follower_mobile': '/odom',
            'leader_arm_left': '/left',
            'leader_arm_right': '/right',
            'leader_head': '/head',
            'leader_lift': '/lift',
            'leader_mobile': '/cmd_vel',
        },
        'topic_type_map': {
            'follower_upper_body': 'sensor_msgs/msg/JointState',
            'follower_mobile': 'nav_msgs/msg/Odometry',
            'leader_arm_left': 'trajectory_msgs/msg/JointTrajectory',
            'leader_arm_right': 'trajectory_msgs/msg/JointTrajectory',
            'leader_head': 'trajectory_msgs/msg/JointTrajectory',
            'leader_lift': 'trajectory_msgs/msg/JointTrajectory',
            'leader_mobile': 'geometry_msgs/msg/Twist',
        },
        'joint_order': {
            'leader_arm_left': ['left_joint'],
            'leader_arm_right': ['right_joint'],
            'leader_head': ['head_joint'],
            'leader_lift': ['lift_joint'],
            'leader_mobile': ['linear_x'],
        },
    }

    restricted = restrict_topic_config('f2', config)

    assert restricted['joint_list'] == [
        'leader_arm_left',
        'leader_arm_right',
    ]
    assert set(restricted['topic_map']) == {
        'follower_upper_body',
        'follower_mobile',
        'leader_arm_left',
        'leader_arm_right',
    }
    assert set(restricted['joint_order']) == {
        'leader_arm_left',
        'leader_arm_right',
    }


def test_f2_catalog_hides_mobile_head_and_lift_controls():
    catalog = [
        {'tag': 'Rotate', 'ports': [{'name': 'angle_deg'}]},
        {
            'tag': 'JointControl',
            'ports': [
                {'name': 'enable_head'},
                {'name': 'head_positions'},
                {'name': 'enable_arms'},
                {'name': 'left_positions'},
                {'name': 'right_positions'},
                {'name': 'enable_lift'},
                {'name': 'lift_position'},
                {'name': 'duration'},
            ],
        },
        {'tag': 'Wait', 'ports': []},
    ]

    restricted = restrict_catalog('f2', catalog)

    assert [entry['tag'] for entry in restricted] == ['JointControl', 'Wait']
    joint_control = restricted[0]
    assert {port['name'] for port in joint_control['ports']} == {
        'enable_arms',
        'left_positions',
        'right_positions',
        'duration',
    }
    assert blocked_node_types('f2') == frozenset({'Rotate'})


def test_f2_loader_rejects_blocked_rotate_node(monkeypatch):
    monkeypatch.setattr(loader_module, 'build_registry', lambda: {})
    loader = TreeLoader(node=object(), blocked_node_types={'Rotate'})
    xml = '''
    <root main_tree_to_execute="MainTree">
      <BehaviorTree ID="MainTree">
        <Rotate name="MoveBase" angle_deg="90"/>
      </BehaviorTree>
    </root>
    '''

    with pytest.raises(ValueError, match='disabled for this robot'):
        loader.load_tree_from_string(xml)
