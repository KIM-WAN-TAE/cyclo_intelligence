"""UI control-loop glue for the explicitly typed insertion feature route."""
import threading
import time

import numpy as np


def accept_response(loop, response, generation, mode, *, activation_at=0.):
    with loop._mode_condition:
        if generation != loop._generation or not loop._running:
            return
        native = loop._native_insertion
        if native is None:
            raise RuntimeError('Insertion features received without a local insertion executor')
        domain = str(getattr(response, 'action_domain', 'physical') or 'physical')
        if domain == 'insertion_features' and mode == 'rlt':
            if not native.active and loop._pending_action_policy_mode != 'rlt':
                return
            native.accept_context(response, activation_at=activation_at)
            return
        if domain == 'physical' and mode == 'base' and native.active:
            data = np.asarray(response.action_list, np.float64)
            if response.chunk_size != loop._tt_rtc_horizon or response.action_dim != 16 or data.size != response.chunk_size*16:
                raise ValueError('Invalid base response while leaving insertion execution')
            chunk = native.handoff_to_base(data.reshape(-1,16))
            loop._processor.clear()
            loop._processor.push_actions(chunk)
            native.stop()
            loop._commit_tt_rtc_action_policy_locked('base')
            loop._tt_rtc_bootstrap_pending = False
            loop._generation += 1
            return
        raise ValueError('Unexpected action domain on the insertion execution route')


def _request(loop, generation, mode, task):
    try:
        response = loop._requester.get_action(task, action_policy_mode=mode,
            action_request_mode='tt_rtc', rtc_delay_steps=0, rtc_action_dim=16,
            rtc_prefix_action_list=[], timeout_s=5.)
        if not response.success:
            raise RuntimeError(response.message)
        accept_response(loop, response, generation, mode)
    except Exception as error:
        loop._handle_tt_rtc_failure(generation, 'Insertion context request failed: '+str(error))


def tick(loop):
    with loop._mode_condition:
        native = loop._native_insertion
        if native is None or not loop._running or loop._robot is None or loop._processor is None:
            return False
        if not native.active:
            if loop._pending_action_policy_mode != 'rlt' or native.pending is None or time.monotonic() < native.activation_at:
                return False
            try:
                native.activate()
                if not native.physical:
                    loop._record_rlt_event('simulation_reset',
                        arrays={'virtual_joint_state': native.virtual_q[None]},
                        publish_to_robot=False, source=native.preview_reset_source)
                loop._processor.clear()
                loop._commit_tt_rtc_action_policy_locked('rlt')
                loop._tt_rtc_bootstrap_pending = False
                loop._stream_handoff_pending = False
            except Exception as error:
                native.stop()
                # No insertion command has been published. Reject this route
                # switch and let the existing VLA queue/refill keep running.
                # Active-insertion failures below still latch a full pause.
                loop._fallback_rlt_to_base_locked(
                    'MLP not started; VLA inference remains active. '+str(error),
                    preserve_buffer=True,
                )
                return False
        if loop._publish_to_robot and not loop._active_rlt_robot_override:
            native.stop()
            loop._latch_tt_rtc_failure_locked('Insertion robot execution requires explicit RLT operator override')
            return True
        try:
            result = native.tick()
            if result is not None:
                command, tag = result
                preview = getattr(loop._robot, 'publish_action_preview', None)
                if callable(preview):
                    preview(command, loop._action_keys)
                if loop._publish_to_robot:
                    loop._robot.publish_action(command, loop._action_keys, command_tag=tag)
                loop._record_rlt_event('action_commanded' if loop._publish_to_robot else 'action_previewed',
                    arrays={'commanded_action': command[None]}, action_policy_mode='rlt',
                    action_request_mode='insertion_step', publish_to_robot=loop._publish_to_robot,
                    execution_verified=False, frame=native.controller.frame-1,
                    feedback_source='arbiter_executed_command' if native.physical else 'virtual_actuator',
                    command_tag=tag)
        except Exception as error:
            native.stop()
            loop._latch_tt_rtc_failure_locked('Insertion execution paused: '+str(error))
            return True
        busy = loop._request_thread is not None and loop._request_thread.is_alive()
        mode = 'base' if loop._pending_action_policy_mode == 'base' else 'rlt'
        needed = mode == 'base' or native.needs_context
        if needed and not busy:
            loop._request_thread = threading.Thread(target=_request,
                args=(loop, loop._generation, mode, loop._task_instruction), daemon=True)
            loop._request_thread.start()
        return True
