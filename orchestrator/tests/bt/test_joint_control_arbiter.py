"""BT arm ownership checks with mocked ROS calls; no hardware access."""
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from orchestrator.bt.actions.joint_control import JointControl


@pytest.fixture
def action():
    action = object.__new__(JointControl)
    action.node = SimpleNamespace(get_publishers_info_by_topic=lambda topic: [],
                                 get_name=lambda: 'bt_node', get_namespace=lambda: '/')
    action._routed_arms = [
        dict(group='arm_left', topic='/intervention/policy/arm_left',
             joint_names=['left'], positions=[.2]),
        dict(group='arm_right', topic='/intervention/policy/arm_right',
             joint_names=['right'], positions=[0.], hold_current=True),
    ]
    action._joint_states = {'/joint_states': SimpleNamespace(name=['left', 'right'], position=[.1, -.3])}
    action._state_received_at = {'/joint_states': time.monotonic()}
    action._stop_event = threading.Event()
    action._lock = threading.Lock()
    action._arbiter_owned = False
    action._publish_channel = Mock()
    action.log_error = Mock()
    action._arbiter_call = Mock(side_effect=lambda name: json.dumps(
        dict(mode='NONE', fault='', sources=dict(policy=dict(ready=True, positions=dict(left=[.2], right=[-.3]))))))
    return action


def test_bt_requests_validated_pair_and_holds_unselected_arm(action):
    action._prepare_arbiter()
    assert action._arbiter_owned
    assert action._routed_arms[1]['positions'] == [-.3]
    assert action._publish_channel.call_count == 2
    assert action._arbiter_call.call_args.args == ('select_policy',)


@pytest.mark.parametrize('mode,fault', [('POLICY', ''), ('WAYPOINT', ''), ('TELEOP', ''), ('NONE', 'fault')])
def test_bt_cannot_take_over_another_controller(action, mode, fault):
    action._arbiter_call.return_value = json.dumps(dict(mode=mode, fault=fault))
    action._arbiter_call.side_effect = None
    with pytest.raises(RuntimeError, match='idle'):
        action._prepare_arbiter()
    action._publish_channel.assert_not_called()


def test_bt_rejects_another_policy_publisher(action):
    action.node.get_publishers_info_by_topic = lambda topic: [SimpleNamespace(node_name='inference', node_namespace='/')]
    with pytest.raises(RuntimeError, match='publisher'):
        action._prepare_arbiter()
    action._publish_channel.assert_not_called()


def test_bt_does_not_select_after_ownership_changed(action):
    action._arbiter_call.side_effect = [json.dumps(dict(mode='NONE')), json.dumps(dict(mode='TELEOP'))]
    with pytest.raises(RuntimeError, match='ownership changed'):
        action._prepare_arbiter()
    assert not action._arbiter_owned


def test_bt_releases_own_lease_on_failure(action):
    action._prepare_arbiter = lambda: setattr(action, '_arbiter_owned', True)
    action._control_loop_body = Mock(side_effect=RuntimeError('test'))
    action._arbiter_call.side_effect = lambda name: json.dumps(dict(mode='POLICY'))
    action._control_loop()
    assert action._result is False
    assert action._arbiter_call.call_args.args == ('select_none',)
    assert not action._arbiter_owned


def test_bt_waits_for_lease_release_before_reporting_success(action):
    from orchestrator.bt.bt_core import NodeStatus
    action._thread = SimpleNamespace(is_alive=lambda: True)
    action._result = True
    assert action.tick() == NodeStatus.RUNNING
    action._thread = SimpleNamespace(is_alive=lambda: False)
    assert action.tick() == NodeStatus.SUCCESS


@pytest.mark.parametrize('duration,expected', [(2.25, (2, 250000000)), (0.9999999999, (1, 0))])
def test_bt_preserves_fractional_duration(action, duration, expected):
    action.duration = duration
    publisher = Mock()
    JointControl._publish_channel(action, dict(joint_names=['left'], positions=[.2], pub=publisher))
    point = publisher.publish.call_args.args[0].points[0]
    assert (point.time_from_start.sec, point.time_from_start.nanosec) == expected
