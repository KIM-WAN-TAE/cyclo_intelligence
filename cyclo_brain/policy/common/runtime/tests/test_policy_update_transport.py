"""Exercise the UI command path through Main, requester and Engine worker."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_process.protocol import (
    POLICY_UPDATE_COMMANDS, EngineCommandResponse, request_from_message,
    request_to_message_kwargs,
)
from engine_process.worker import EngineWorker
from main_runtime.inference_requester import InferenceRequester
from main_runtime.service_handler import ServiceHandler
from main_runtime.session_state import SessionState


def pipeline(engine, *, loaded=True):
    worker = EngineWorker(engine)
    calls = []

    def call(request, timeout_s):
        calls.append((request, timeout_s))
        # Include the message conversion used by the Zenoh boundary.
        return worker.handle(request_from_message(SimpleNamespace(
            **request_to_message_kwargs(request))))

    requester = InferenceRequester(SimpleNamespace(call=call))
    session = SessionState(loaded=loaded)
    loop = Mock()
    handler = ServiceHandler(session, requester, loop,
        lambda **kwargs: SimpleNamespace(**kwargs))
    return handler, requester, session, loop, calls


@pytest.mark.parametrize('command', sorted(POLICY_UPDATE_COMMANDS))
def test_policy_updates_reach_engine_without_selecting_action_route(command):
    engine = Mock()
    engine.policy_update_command.return_value = {
        'success': True, 'message': json.dumps({'auto_apply': False, 'can_apply': False})}
    handler, _, session, loop, calls = pipeline(engine)
    response = handler.handle(SimpleNamespace(command=command,
        rlt_bundle_path='/workspace/rlt/bundle', rlt_dataset_paths=['/workspace/data'],
        rlt_max_updates=123))
    assert response.success
    assert json.loads(response.message) == {'auto_apply': False, 'can_apply': False}
    forwarded = engine.policy_update_command.call_args.args[0]
    assert forwarded.command == command
    assert forwarded.rlt_bundle_path == '/workspace/rlt/bundle'
    assert forwarded.rlt_dataset_paths == ['/workspace/data']
    assert forwarded.rlt_max_updates == 123
    assert forwarded.seq_id == 1
    assert calls[0][1] == 5.0
    assert not loop.mock_calls
    assert not session.running
    engine.load_policy.assert_not_called()
    engine.get_action_chunk.assert_not_called()


def test_policy_updates_require_load_and_preserve_engine_rejection():
    engine = Mock()
    handler, _, session, _, calls = pipeline(engine, loaded=False)
    request = SimpleNamespace(command=8, rlt_bundle_path='/wrong')
    assert handler.handle(request).message == 'LOAD first'
    assert not calls
    session.loaded = True
    engine.policy_update_command.return_value = {
        'success': False, 'message': 'Selected RLT bundle differs from the loaded bundle'}
    response = handler.handle(request)
    assert not response.success
    assert response.message == 'Selected RLT bundle differs from the loaded bundle'


def test_backend_without_policy_updates_returns_clear_error():
    handler, _, _, _, _ = pipeline(SimpleNamespace())
    response = handler.handle(SimpleNamespace(command=8))
    assert not response.success
    assert 'does not support RLT policy updates' in response.message


def test_policy_update_stale_response_is_rejected():
    requester = InferenceRequester(SimpleNamespace(call=lambda *_args, **_kwargs:
        EngineCommandResponse(success=True, seq_id=999, message='{}')))
    response = requester.policy_update_command(SimpleNamespace(command=8))
    assert not response.success
    assert 'stale engine response discarded' in response.message
