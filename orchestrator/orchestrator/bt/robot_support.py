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

"""Robot-specific safety policy for the Behavior Tree runtime."""

from collections.abc import Mapping


DEFAULT_BT_ROBOT_TYPE = 'ffw_sg2_rev1'
SUPPORTED_BT_ROBOT_TYPES = frozenset({DEFAULT_BT_ROBOT_TYPE, 'f2'})

# F2 BT support starts fail-closed for the OMX kitting contract. Head, lift,
# and mobile-base actuation require a separately versioned task profile and
# must not become available merely because the global robot config lists them.
_ACTION_GROUP_ALLOWLISTS = {
    'f2': frozenset({'arm_left', 'arm_right'}),
}

_BLOCKED_NODE_TYPES = {
    'f2': frozenset({'Rotate'}),
}

_F2_JOINT_CONTROL_PORTS = frozenset({
    'enable_arms',
    'left_positions',
    'right_positions',
    'duration',
})


def validate_bt_robot_type(robot_type: str) -> str:
    """Return a supported normalized robot type or fail closed."""
    normalized = str(robot_type or '').strip() or DEFAULT_BT_ROBOT_TYPE
    if normalized not in SUPPORTED_BT_ROBOT_TYPES:
        supported = ', '.join(sorted(SUPPORTED_BT_ROBOT_TYPES))
        raise ValueError(
            f'BT supports robot types [{supported}]; got {normalized}'
        )
    return normalized


def allowed_action_groups(robot_type: str) -> frozenset[str] | None:
    """Return the robot-specific action allowlist; ``None`` means unchanged."""
    normalized = validate_bt_robot_type(robot_type)
    return _ACTION_GROUP_ALLOWLISTS.get(normalized)


def select_action_groups(robot_type: str, action_groups: Mapping) -> dict:
    """Select only action groups the BT may expose for ``robot_type``."""
    normalized = validate_bt_robot_type(robot_type)
    selected = dict(action_groups)
    allowlist = allowed_action_groups(normalized)
    if allowlist is None:
        return selected

    missing = sorted(allowlist - set(selected))
    if missing:
        raise ValueError(
            f'BT config for {normalized} is missing required action groups: '
            f'{missing}'
        )
    return {
        name: config
        for name, config in selected.items()
        if name in allowlist
    }


def is_action_group_allowed(robot_type: str, group_name: str) -> bool:
    """Return whether a leader/action group is permitted for this BT."""
    normalized = validate_bt_robot_type(robot_type)
    logical_name = str(group_name or '').strip()
    if logical_name.startswith('leader_'):
        logical_name = logical_name[len('leader_'):]
    allowlist = allowed_action_groups(normalized)
    return allowlist is None or logical_name in allowlist


def restrict_topic_config(robot_type: str, topic_config: Mapping) -> dict:
    """Remove prohibited leader/action groups from a legacy BT topic config."""
    normalized = validate_bt_robot_type(robot_type)
    config = dict(topic_config)
    if allowed_action_groups(normalized) is None:
        return config

    def keep_group(group_name: str) -> bool:
        return (
            str(group_name).startswith('follower_')
            or is_action_group_allowed(normalized, group_name)
        )

    config['joint_list'] = [
        group for group in config.get('joint_list', [])
        if is_action_group_allowed(normalized, group)
    ]
    config['joint_topic_list'] = [
        entry for entry in config.get('joint_topic_list', [])
        if keep_group(str(entry).split(':', 1)[0])
    ]
    config['joint_topic_type_list'] = [
        entry for entry in config.get('joint_topic_type_list', [])
        if keep_group(str(entry).split(':', 1)[0])
    ]
    for key in ('topic_map', 'topic_type_map'):
        config[key] = {
            group: value
            for group, value in config.get(key, {}).items()
            if keep_group(group)
        }
    config['joint_order'] = {
        group: value
        for group, value in config.get('joint_order', {}).items()
        if is_action_group_allowed(normalized, group)
    }
    return config


def blocked_node_types(robot_type: str) -> frozenset[str]:
    """Return BT node tags prohibited for this robot profile."""
    normalized = validate_bt_robot_type(robot_type)
    return _BLOCKED_NODE_TYPES.get(normalized, frozenset())


def restrict_catalog(robot_type: str, catalog: list[dict]) -> list[dict]:
    """Remove nodes and ports that the robot profile cannot execute."""
    normalized = validate_bt_robot_type(robot_type)
    blocked = blocked_node_types(normalized)
    restricted = []
    for raw_entry in catalog:
        entry = dict(raw_entry)
        if entry.get('tag') in blocked:
            continue
        if normalized == 'f2' and entry.get('tag') == 'JointControl':
            entry['ports'] = [
                dict(port)
                for port in entry.get('ports', [])
                if port.get('name') in _F2_JOINT_CONTROL_PORTS
            ]
        restricted.append(entry)
    return restricted
