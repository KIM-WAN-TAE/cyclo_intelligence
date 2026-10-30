"""Local 15 Hz insertion execution, fed by asynchronous frozen GR00T contexts.

Only joint commands leave this process. Engine feature payloads never enter an
absolute-joint action timeline. Preview uses an isolated virtual actuator;
physical execution requires fresh measured joints and a tagged arbiter ack.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np


class NativeInsertionExecution:
    def __init__(self, bundle_path, robot, *, publish_to_robot):
        import torch
        from cyclo_brain.model.mlp import RLTGaussianChunkActor
        from runtime.rlt_insertion import FrozenInsertionAnchor, InsertionStepController, _file, _module

        # This is the command process; the GPU/GR00T process is independent.
        torch.set_num_threads(1)
        self.torch = torch
        self.root = Path(bundle_path)
        manifest = json.loads((self.root/'manifest.json').read_text())
        request = json.loads((self.root/'training_request.json').read_text())
        if manifest['spec']['action_codec_id'] != 'task100002.insertion_constant_residual/v1':
            raise ValueError('Local insertion executor received a different codec')
        artifact = manifest['artifacts']['rlt_actor']
        path = _file(self.root, artifact['relative_path'], artifact['sha256'])
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['spec'] != manifest['spec'] or saved['spec_fingerprint'] != manifest['spec_fingerprint']:
            raise ValueError('Local insertion actor contract disagrees with loaded bundle')
        self.actor = RLTGaussianChunkActor(2048, 16, 10, 16,
            fixed_standard_deviation=saved['config']['fixed_standard_deviation'], hidden_dims=saved['actor_hidden_dims'])
        self.actor.load_state_dict(saved['actor'], strict=True)
        self.actor.eval().requires_grad_(False)
        if not all(bool(torch.isfinite(p).all()) for p in self.actor.parameters()):
            raise ValueError('Non-finite local insertion actor')
        codec = request['controller_extension']['action_codec']
        self.center = np.asarray(codec['state_center'], np.float32)
        self.scale = np.asarray(codec['state_scale'], np.float32)
        anchor = FrozenInsertionAnchor(self.root)
        anchor.prepare_coordinates()
        path = _file(self.root, 'command_feedback.py', request['execution_extension']['postprocessor_source_sha256'])
        feedback = _module(path, '_cyclo_main_insertion_feedback').CommandFeedbackCorrection(**request['execution_extension']['parameters'])
        self.controller = InsertionStepController(anchor, feedback)
        self.robot = robot
        self.physical = bool(publish_to_robot)
        self.preview_reset = None
        self.preview_reset_source = None
        if self.physical:
            robot.enable_executed_command_feedback()
        else:
            # A fine-insertion rollout cannot start from the stationary real
            # robot's open-gripper pickup pose. This is a virtual reset only;
            # it must never become an initial-pose command to the real robot.
            from runtime.rlt_insertion_offline import _longest_segment
            record = manifest['training_round']['replay']['artifact']
            replay_path = _file(self.root, 'replay_cache/replay.pt', record['sha256'])
            replay = torch.load(replay_path, map_location='cpu', weights_only=True)
            if replay['spec'] != manifest['spec']:
                raise ValueError('Insertion simulation reset contract disagrees with the actor')
            rows = replay['metadata']['row_provenance']
            first = _longest_segment(rows)[0]
            self.preview_reset = (replay['tensors']['proprio'][first].numpy()*self.scale+self.center).astype(np.float32)
            self.preview_reset_source = {'run': rows[first]['run'], 'frame': rows[first]['start']}
            del replay
        self.active = False
        self.pending = None
        self.activation_at = 0.
        self.next_due = 0.
        self.last_command = None
        self.last_tag = None
        self.last_sent_at = None
        self.session_id = uuid4().hex[:12]
        self.max_context_age_s = 1.5
        self.frame_work_max_s = 0.
        self.command_count = 0

    def _measured(self):
        groups = self.robot.get_joint_positions()
        parts = []
        for key in ('follower_arm_left', 'follower_arm_right'):
            value = np.asarray(groups.get(key), dtype=np.float32)
            if value.shape != (8,) or not np.isfinite(value).all():
                raise RuntimeError('Insertion requires sixteen measured arm/gripper joints')
            if self.physical:
                timestamp = self.robot.get_joint_timestamp(key)
                age = float('inf') if timestamp is None else time.time()-float(timestamp)
                if not 0 <= age <= .2:
                    raise RuntimeError('Insertion measured joint feedback is missing or stale')
            parts.append(value)
        return np.concatenate(parts)

    def accept_context(self, response, *, activation_at=0.):
        if getattr(response, 'action_domain', '') != 'insertion_features':
            raise ValueError('Insertion context cannot contain absolute joint actions')
        z = np.asarray(response.rlt_z_rl, np.float32)
        reference = np.asarray(response.rlt_reference_actions, np.float32)
        timestamp = int(response.rlt_context_time_ns)
        age = (time.time_ns()-timestamp)/1e9
        if z.size != 2048 or reference.size != 160 or not np.isfinite(z).all() or not np.isfinite(reference).all() or not 0 <= age <= self.max_context_age_s:
            raise ValueError('Insertion context shape/values/freshness invalid')
        if self.pending is not None:
            raise RuntimeError('Unconsumed insertion context already exists')
        self.pending = (z.reshape(1,2048).copy(), reference.reshape(1,10,16).copy(), timestamp)
        self.activation_at = max(0., float(activation_at))

    def validate_entry_pose(self):
        """Read-only preflight, repeated at activation after feature inference."""
        q = self._measured() if self.physical else self.preview_reset.copy()
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError('Invalid insertion preview handoff state')
        if self.physical:
            distance = np.abs((q-self.center)/self.scale)
            outside = np.flatnonzero(distance > 6)
            if outside.size:
                details = ', '.join(
                    f'{"left" if i < 8 else "right"} '
                    f'{"gripper" if i % 8 == 7 else "joint " + str(i % 8 + 1)}: '
                    f'{q[i]:.3f} rad (allowed {self.center[i]-6*self.scale[i]:.3f}'
                    f'..{self.center[i]+6*self.scale[i]:.3f})'
                    for i in outside
                )
                raise ValueError(
                    'Current grasp/joint pose is outside the insertion training range; '
                    'prepare the insertion entry pose before enabling MLP. ' + details
                )
        return q

    def activate(self):
        if self.pending is None:
            raise RuntimeError('Wait for the first insertion feature context')
        self.virtual_q = self.validate_entry_pose()
        self.virtual_executed = self.virtual_q[8:15].astype(np.float64)
        self.controller.reset(self.virtual_q)
        self.last_command = self.virtual_q.copy()
        self.last_tag = None
        self.last_sent_at = None
        self.next_due = time.monotonic()
        self.active = True

    def stop(self):
        self.active = False
        self.pending = None
        self.last_tag = None
        self.last_sent_at = None

    @property
    def needs_context(self):
        return self.active and self.pending is None

    def _set_residual(self, measured):
        if self.pending is None:
            raise RuntimeError('Insertion feature refill missed the next ten-frame boundary')
        z, reference, timestamp = self.pending
        age = (time.time_ns()-timestamp)/1e9
        if not 0 <= age <= self.max_context_age_s:
            raise RuntimeError('Insertion feature context expired')
        torch = self.torch
        with torch.inference_mode():
            proprio = torch.from_numpy(((measured-self.center)/self.scale)[None])
            raw = self.actor(torch.from_numpy(z), proprio, torch.from_numpy(reference))
            residual = (torch.tanh(raw[0,0,8:15])*.0005).numpy()
        self.controller.set_residual(residual)
        self.pending = None

    def tick(self):
        if not self.active or time.monotonic() < self.next_due:
            return None
        start = time.monotonic()
        if self.controller.frame % 10 == 0 and self.pending is None:
            # Allow at most one source period of inference jitter. Keep the
            # previous actuator target without advancing the controller or
            # reusing an expired residual. Longer outages still pause.
            if start-self.next_due <= 1/15:
                return None
            raise RuntimeError('Insertion feature refill missed the next ten-frame boundary')
        measured = self._measured() if self.physical else self.virtual_q.copy()
        if self.physical:
            try:
                previous = self.robot.get_executed_command('arm_right', max_age_s=.2, expected_tag=self.last_tag)[:7]
            except RuntimeError as error:
                if 'acknowledgement is pending' in str(error) and self.last_sent_at is not None and start-self.last_sent_at < .2:
                    return None
                raise
        else:
            previous = self.virtual_executed.copy()
        frame = self.controller.frame
        if frame % 10 == 0:
            self._set_residual(measured)
        command = self.controller.step(measured, previous, frame=frame)
        if self.physical and np.max(np.abs(command[8:15]-previous)) > .015:
            raise RuntimeError('Insertion right-arm increment exceeds the conservative robot limit of .015 rad; prepare a compatible insertion entry pose')
        work = time.monotonic()-start
        self.frame_work_max_s = max(self.frame_work_max_s, work)
        if work > 1/15:
            raise RuntimeError('Insertion per-frame work exceeded the 15 Hz budget')
        tag = f'cyclo-rlt:{self.session_id}:{frame}'
        self.last_command = command.copy()
        self.last_tag = tag
        self.last_sent_at = time.monotonic()
        self.next_due = max(self.next_due+1/15, self.last_sent_at+1/30)
        self.command_count += 1
        if not self.physical:
            self.virtual_executed = command[8:15].astype(np.float64)
            delta = (1-np.exp(-(1/15)/.08))*(command-self.virtual_q)
            self.virtual_q = (self.virtual_q+np.clip(delta,-1.5/15,1.5/15)).astype(np.float32)
        return command, tag

    def handoff_to_base(self, chunk):
        chunk = np.asarray(chunk, np.float64).copy()
        if chunk.ndim != 2 or chunk.shape[1] != 16 or not np.isfinite(chunk).all():
            raise ValueError('Invalid base handoff chunk')
        source = self.last_command.astype(np.float64)
        # Preserve a closed tool gripper on the return to VLA, as in the
        # existing MLP->VLA path. Position joints transition at <= .25 rad/s.
        if source[15] >= .7:
            chunk[:,15] = source[15]
        frames = max(1, int(np.ceil(np.max(np.abs(chunk[0]-source))/(.25/15))))
        if frames > 15*60:
            raise RuntimeError('Insertion-to-base handoff exceeds 60 seconds')
        ramp = source[None]+np.arange(1,frames+1)[:,None]/frames*(chunk[0]-source)
        return np.concatenate((ramp,chunk[1:]),axis=0)
