#!/usr/bin/env python3
#
# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0

"""External InferenceCommand handler for the Main process."""

from __future__ import annotations

import math
from typing import List, Optional

from engine_process.protocol import POLICY_UPDATE_COMMANDS


CMD_LOAD, CMD_START, CMD_PAUSE, CMD_RESUME, CMD_STOP, CMD_UNLOAD = 0, 1, 2, 3, 4, 5
CMD_UPDATE_INSTRUCTION = 6
CMD_SET_ACTION_POLICY = 7


class ServiceHandler:
    def __init__(self, session, requester, control_loop, response_factory):
        self._session = session
        self._requester = requester
        self._control_loop = control_loop
        self._response_factory = response_factory

    def handle(self, request):
        cmd = int(request.command)
        try:
            if cmd == CMD_LOAD:
                return self._load(request)
            if cmd == CMD_START:
                return self._start(request)
            if cmd == CMD_PAUSE:
                return self._pause()
            if cmd == CMD_RESUME:
                return self._resume(request)
            if cmd == CMD_STOP:
                return self._stop()
            if cmd == CMD_UNLOAD:
                return self._unload()
            if cmd == CMD_UPDATE_INSTRUCTION:
                return self._update_instruction(request)
            if cmd == CMD_SET_ACTION_POLICY:
                return self._set_action_policy(request)
            if cmd in POLICY_UPDATE_COMMANDS:
                if not self._session.loaded:
                    return self._make_response(False, "LOAD first")
                response = self._requester.policy_update_command(request)
                return self._make_response(response.success, response.message)
            return self._make_response(False, f"Unknown command: {cmd}")
        except Exception as e:
            return self._make_response(False, str(e))

    def _load(self, request):
        if self._session.loaded:
            return self._make_response(False, "policy already loaded - UNLOAD first")
        if not request.model_path:
            return self._make_response(False, "model_path is required")
        if not request.robot_type:
            return self._make_response(False, "robot_type is required")

        control_hz = float(getattr(request, "control_hz", 0.0) or 0.0)
        if getattr(request, "action_request_mode", "") == "tt_rtc":
            if not math.isfinite(control_hz) or (control_hz != 0 and control_hz < 15):
                return self._make_response(False, "TT-RTC Control Hz must be at least 15")

        initial_pose_sync_duration_s = (
            float(getattr(request, "initial_pose_sync_duration_s", 0.0)) or 5.0
        )
        if (
            not math.isfinite(initial_pose_sync_duration_s)
            or not 1.0 <= initial_pose_sync_duration_s <= 60.0
        ):
            return self._make_response(
                False,
                "initial_pose_sync_duration_s must be between 1.0 and 60.0",
            )

        response = self._requester.load_policy(request)
        if not response.success:
            return self._make_response(False, response.message)

        action_keys = list(response.action_keys)
        try:
            self._configure_loaded_policy(request, response, action_keys, control_hz,
                                          initial_pose_sync_duration_s)
        except Exception:
            self._control_loop.deconfigure()
            self._requester.unload_policy()
            raise
        self._session.mark_loaded(
            robot_type=request.robot_type,
            task_instruction=request.task_instruction or "",
            action_keys=action_keys,
            publish_to_robot=bool(getattr(request, "publish_to_robot", False)),
        )
        return self._make_response(True, response.message or "loaded", action_keys)

    def _configure_loaded_policy(self, request, response, action_keys, control_hz,
                                 initial_pose_sync_duration_s):
        self._control_loop.configure(
            robot_type=request.robot_type,
            task_instruction=request.task_instruction or "",
            action_keys=action_keys,
            publish_to_robot=bool(getattr(request, "publish_to_robot", False)),
            action_request_mode=getattr(request, "action_request_mode", "async"),
            rlt_enabled=bool(getattr(request, "rlt_enabled", False)),
            rlt_execution_mode=str(getattr(response, "rlt_execution_mode", "") or ""),
            rlt_bundle_path=str(getattr(request, "rlt_bundle_path", "") or ""),
            tt_rtc_horizon=int(getattr(response, "chunk_size", 0) or 16),
            tt_rtc_action_dim=int(getattr(response, "action_dim", 0) or 19),
            control_hz=control_hz,
            initial_pose_sync=bool(getattr(request, "initial_pose_sync", False)),
            initial_pose_sync_duration_s=initial_pose_sync_duration_s,
            defer_initial_pose_sync_activation=(
                bool(getattr(request, "initial_pose_sync", False))
                and bool(
                    getattr(
                        request,
                        "initial_pose_sync_defer_activation",
                        False,
                    )
                )
            ),
        )

    def _start(self, request):
        publish_to_robot = self._require_loaded_publish_mode(request)
        sync_duration_s = self._control_loop.start(publish_to_robot=publish_to_robot)
        self._session.mark_running()
        return self._make_response(
            True,
            "syncing" if sync_duration_s > 0.0 else "running",
            initial_pose_sync_duration_s=sync_duration_s,
        )

    def _pause(self):
        if not self._session.running:
            raise RuntimeError("not running")
        if not self._control_loop.pause():
            return self._make_response(False, "current-pose hold failed; retry STOP")
        self._session.mark_paused()
        return self._make_response(True, "paused")

    def _resume(self, request):
        publish_to_robot = self._require_loaded_publish_mode(request)
        task_instruction = request.task_instruction or self._session.task_instruction
        self._control_loop.set_task_instruction(task_instruction)
        sync_duration_s = self._control_loop.start(publish_to_robot=publish_to_robot)
        self._session.mark_resumed(task_instruction)
        return self._make_response(
            True,
            "syncing" if sync_duration_s > 0.0 else "resumed",
            initial_pose_sync_duration_s=sync_duration_s,
        )

    def _require_loaded_publish_mode(self, request) -> bool:
        """Prevent START/RESUME from bypassing Engine load-time safety checks."""

        requested = bool(getattr(request, "publish_to_robot", False))
        loaded = bool(getattr(self._session, "publish_to_robot", False))
        if requested != loaded:
            raise RuntimeError(
                "Deploy Target differs from the loaded policy; STOP, UNLOAD, "
                "then LOAD again with the requested simulation/robot target"
            )
        return loaded

    def _stop(self):
        if not self._control_loop.stop():
            return self._make_response(False, "current-pose hold failed; retry STOP")
        self._session.mark_stopped()
        return self._make_response(True, "stopped")

    def _unload(self):
        if self._control_loop.initial_pose_sync_hold_required():
            return self._make_response(
                False,
                "current-pose hold is pending; retry STOP before UNLOAD",
            )
        self._control_loop.deconfigure()
        response = self._requester.unload_policy()
        self._session.mark_unloaded()
        if not response.success:
            return self._make_response(False, response.message)
        return self._make_response(True, response.message or "unloaded")

    def _update_instruction(self, request):
        if not self._session.loaded:
            return self._make_response(False, "LOAD first")
        if not self._session.running:
            return self._make_response(False, "not running - START first")
        new_instruction = (request.task_instruction or "").strip()
        if not new_instruction:
            return self._make_response(False, "task_instruction must be non-empty")
        self._session.task_instruction = new_instruction
        self._control_loop.set_task_instruction(new_instruction)
        return self._make_response(True, f'instruction updated: "{new_instruction}"')

    def _set_action_policy(self, request):
        if not self._session.loaded:
            return self._make_response(False, "LOAD first")
        if not self._session.running:
            return self._make_response(False, "not running - START first")
        mode = str(getattr(request, "action_policy_mode", "") or "").strip().lower()
        success, message = self._control_loop.set_action_policy(
            mode,
            allow_robot_rlt=bool(
                getattr(request, "rlt_robot_override", False)
            ),
            timeout_s=5.0,
        )
        native = getattr(self._control_loop, '_native_insertion', None)
        if success and mode == 'rlt' and native is not None and not native.physical:
            message += '; simulation reset to recorded insertion state; robot output disabled'
        return self._make_response(success, message)

    def _make_response(
        self,
        success: bool,
        message: str = "",
        action_keys: Optional[List[str]] = None,
        initial_pose_sync_duration_s: float = 0.0,
    ):
        return self._response_factory(
            success=bool(success),
            message=str(message),
            action_keys=list(action_keys) if action_keys else [],
            initial_pose_sync_duration_s=float(initial_pose_sync_duration_s),
        )
