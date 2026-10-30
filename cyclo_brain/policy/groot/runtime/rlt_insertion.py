"""Explicit per-frame runtime for the Task100002 constant-residual codec.

The ordinary TT-RTC consumer executes absolute-joint chunks. This controller
instead recomputes the archived anchor at 15 Hz with fresh joints and executed
command feedback. It deliberately refuses that chunk API rather than treating
residual coordinates as absolute joint targets.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from cyclo_brain.algorithm.common import file_sha256
from .rlt_adapter import GR00TRLTInferenceAdapter
from .rlt_provenance import (
    RLTProvenanceError, _read_json, canonical_sha256,
    validate_stage1_encoder_provenance, validate_stage2_bundle_provenance,
)

CODEC = "task100002.insertion_constant_residual/v1"
_SOURCE_LOCK = threading.RLock()


class _PreparedKinematics:
    """Cache URDF parsing while preserving the archived FK operations/order."""
    def __init__(self, original):
        from scipy.spatial.transform import Rotation

        self.joints = original.joints
        self.records = []
        self.transforms = {'base_link': np.eye(4)}
        self.values = {}
        known = {"base_link"}
        pending = list(self.joints)
        while pending:
            progressed = False
            for joint in pending[:]:
                parent = joint.find('parent').get('link')
                if parent not in known:
                    continue
                origin = joint.find('origin')
                transform = np.eye(4)
                if origin is not None:
                    transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                    transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                axis = joint.find('axis')
                axis = np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.array([1., 0., 0.])
                mimic = joint.find('mimic')
                mimic = None if mimic is None else (mimic.get('joint'), float(mimic.get('multiplier', 1)), float(mimic.get('offset', 0)))
                child = joint.find('child').get('link')
                self.records.append((parent, child, joint.get('name'), joint.get('type'), transform, axis, mimic))
                known.add(child); pending.remove(joint); progressed = True
            if not progressed:
                raise ValueError('Disconnected insertion URDF')

    def fk(self, q):
        from scipy.spatial.transform import Rotation

        transforms = self.transforms
        changed = {'base_link': False}
        for parent, child, name, kind, origin, axis, mimic in self.records:
            value = q.get(name, 0.)
            if mimic is not None:
                source, multiplier, offset = mimic
                value = q.get(source, 0.) * multiplier + offset
            if name in self.values and value == self.values[name] and not changed[parent]:
                changed[child] = False
                continue
            motion = np.eye(4)
            if kind in ('revolute', 'continuous'):
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            elif kind == 'prismatic':
                motion[:3, 3] = axis * value
            transforms[child] = transforms[parent] @ origin @ motion
            self.values[name] = value
            changed[child] = True
        return transforms.copy()


def _prepared_jacobian(arm):
    """Batch independent column cross products; retain the original IK solve."""
    from scipy.spatial.transform import Rotation

    columns = {index: column for column, index in enumerate(arm.indices)}

    def calculate(q):
        transform = np.eye(4)
        origins = np.empty((7, 3))
        axes = np.empty((7, 3))
        for origin, axis, kind, index in arm.chain:
            transform = transform @ origin
            column = columns.get(index)
            if column is not None:
                origins[column] = transform[:3, 3]
                axes[column] = transform[:3, :3] @ axis
            motion = np.eye(4)
            value = q[index] if index is not None else 0.
            if kind in ('revolute', 'continuous'):
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            elif kind == 'prismatic':
                motion[:3, 3] = axis * value
            transform = transform @ motion
        jacobian = np.empty((6, 7))
        jacobian[:3] = np.cross(axes, transform[:3, 3] - origins).T
        jacobian[3:] = axes.T
        return transform, jacobian

    return calculate


def _file(root, relative, digest=None):
    path = root / relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise RLTProvenanceError(f"Insertion runtime file is missing or unsafe: {path}")
    if digest is not None and file_sha256(path) != digest:
        raise RLTProvenanceError(f"Insertion runtime file checksum disagrees: {path}")
    return path


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        # Read-only archives: do not create bytecode caches in the bundle.
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except Exception:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def validate_insertion_bundle(bundle, shadow, provenance):
    """Validate this legacy schema without rewriting its trained identities."""
    root = bundle.root
    manifest = _read_json(root / "manifest.json", "insertion manifest", maximum_bytes=4 * 1024**2)
    request = _read_json(root / "training_request.json", "insertion request", maximum_bytes=1024**2)
    contract = shadow.encoder.representation_contract
    if contract.get("schema") != "task100002.insertion_rlt_representation/v1":
        raise RLTProvenanceError("Unsupported insertion representation schema")
    nested = contract.get("checkpoint", {})
    mapping = {
        "weight_fingerprint": "policy_weight_fingerprint",
        "checkpoint_fingerprint": "policy_checkpoint_fingerprint",
        "processor_fingerprint": "policy_processor_fingerprint",
        "action_normalization_id": "action_normalization_id",
        "action_codec_id": "action_codec_id",
    }
    validate_stage1_encoder_provenance({dst: nested.get(src) for src, dst in mapping.items()}, provenance)
    if contract.get("model_frozen") is not True or contract.get("camera_order") != ["cam_left_head", "cam_left_wrist", "cam_right_wrist"]:
        raise RLTProvenanceError("Insertion frozen-model/camera contract disagrees")
    if contract.get("embeddings", {}).get("source") != "raw_backbone_features_before_action_head" or contract["embeddings"].get("width") != shadow.spec.rl_token_dim:
        raise RLTProvenanceError("Insertion feature extraction contract disagrees")
    if manifest.get("spec") != asdict(shadow.spec) or manifest.get("spec_fingerprint") != canonical_sha256(asdict(shadow.spec)):
        raise RLTProvenanceError("Insertion manifest and actor spec disagree")
    if manifest.get("source", {}).get("representation_contract_fingerprint") != shadow.spec.reference_contract_fingerprint or shadow.encoder.representation_contract_fingerprint != shadow.spec.reference_contract_fingerprint:
        raise RLTProvenanceError("Insertion encoder representation identity disagrees")
    extension = request.get("controller_extension", {})
    codec = extension.get("action_codec", {})
    normalization_id = "sha256:" + canonical_sha256(codec)
    if extension.get("format") != "task100002.legacy_residual_native_bundle_adapter/v1" or codec.get("format") != CODEC:
        raise RLTProvenanceError("Unsupported insertion controller/codec")
    if extension.get("default_absolute_joint_decoder_compatible") is not False:
        raise RLTProvenanceError("Insertion codec must not use absolute-joint decoding")
    if codec.get("active_indices") != list(range(8, 15)) or codec.get("scale_rad") != .0005 or codec.get("chunk_length") != 10 or codec.get("anchor_control_hz") != 15:
        raise RLTProvenanceError("Unsupported insertion residual/timing contract")
    center = np.asarray(codec.get("state_center"), dtype=np.float64)
    scale = np.asarray(codec.get("state_scale"), dtype=np.float64)
    if center.shape != (16,) or scale.shape != (16,) or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise RLTProvenanceError("Invalid insertion state normalization")
    if shadow.spec.action_normalization_id != normalization_id or extension.get("action_normalization_id") != normalization_id:
        raise RLTProvenanceError("Insertion codec normalization checksum disagrees")
    if (shadow.spec.action_dim, shadow.spec.proprio_dim, shadow.spec.reference_horizon, shadow.spec.chunk_length, shadow.spec.action_hz) != (16, 16, 32, 10, 15):
        raise RLTProvenanceError("Unsupported insertion inference dimensions/timing")
    # Reuse the ordinary manifest/round/source checks with the actual, explicit
    # actor codec. Only the actor coordinate system differs from GR00T's.
    actor_provenance = SimpleNamespace(**{**asdict(provenance), "action_normalization_id": normalization_id, "action_codec_id": CODEC})
    validate_stage2_bundle_provenance(root, spec=shadow.spec, provenance=actor_provenance)
    artifacts = manifest.get("artifacts", {})
    for key, path in (("rlt_actor", bundle.actor), ("rl_token_encoder", bundle.encoder)):
        record = artifacts.get(key, {})
        if record.get("relative_path") != str(path.relative_to(root)) or record.get("byte_count") != path.stat().st_size:
            raise RLTProvenanceError(f"Insertion artifact record disagrees: {key}")
        _file(root, record["relative_path"], record.get("sha256"))
    if extension.get("anchor_checkpoint") != "round03/actor.pt" or codec.get("anchor_sha256") != extension.get("anchor_sha256"):
        raise RLTProvenanceError("Insertion anchor identity disagrees")
    _file(root, "round03/actor.pt", extension["anchor_sha256"])
    _file(root, "experiment.json", extension.get("experiment_sha256"))
    execution = request.get("execution_extension", {})
    if execution.get("format") != "task100002.previous_executed_command_feedback/v1" or execution.get("parameters") != {"maximum_bias_rad": .004, "enabled": True} or execution.get("base_runtime_source_sha256") != extension.get("adapter_source_sha256"):
        raise RLTProvenanceError("Unsupported insertion executed-command feedback contract")
    _file(root, "command_feedback.py", execution.get("postprocessor_source_sha256"))
    return request


class FrozenInsertionAnchor:
    """Run the archived neural anchor and its original coordinate decoder.

    Extract only inference definitions from the hash-verified archive: its
    top-level reward/training imports are not inference dependencies.
    """
    def __init__(self, root):
        self.root = Path(root)
        checkpoint = torch.load(_file(self.root, "round03/actor.pt"), map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "task100002.insertion_actor/v1" or checkpoint.get("architecture") not in ("relative_tool", "relative_palm") or checkpoint.get("execution_steps") != 1 or checkpoint.get("observation_features") != "proprio":
            raise ValueError("Unsupported archived insertion anchor")
        _file(self.root, "experiment.json", checkpoint["experiment_sha256"])
        source = _file(self.root, "round03/actor_runtime.py", checkpoint["source_sha256"])
        coordinates = _file(self.root, "round03/" + checkpoint["coordinate_source_file"], checkpoint["coordinate_source_sha256"])
        urdf = _file(self.root, "f2_prepared.urdf", checkpoint["urdf_sha256"])
        self.checkpoint = checkpoint
        self.urdf = urdf
        self.coordinate_source = coordinates
        names = {"Actor", "feature", "time_features", "visual_features"}
        tree = ast.parse(source.read_text())
        tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
        if {node.name for node in tree.body} != names:
            raise ValueError("Archived anchor inference definitions are incomplete")
        namespace = {"np": np, "torch": torch, "nn": nn, "SCALE": .35}
        exec(compile(tree, str(source), "exec"), namespace)
        self.feature = namespace["feature"]
        self.time_features = namespace["time_features"]
        self.mean = checkpoint["mean"].numpy()
        self.std = checkpoint["std"].numpy()
        self.columns = checkpoint["columns"].numpy()
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError("Invalid anchor normalization")
        self.actor = namespace["Actor"](len(self.mean), checkpoint["architecture"], checkpoint["action_center"], checkpoint["action_scale"], checkpoint["mean"], checkpoint["std"], 1).eval().requires_grad_(False)
        self.actor.load_state_dict(checkpoint["actor"], strict=True)
        if not all(bool(torch.isfinite(p).all()) for p in self.actor.parameters()):
            raise ValueError("Non-finite archived anchor weights")
        self.coordinates = None

    def dependency_status(self):
        result = {}
        for name in ("prepare.py", "corrected_replay.py"):
            result[name] = next((str(p) for p in (self.root / "support" / name, self.root / name, self.root / "round03" / name, self.root / "runtime_dependencies" / name) if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(self.root.resolve())), None)
        return result

    def prepare_coordinates(self):
        status = self.dependency_status()
        missing = [name for name, path in status.items() if path is None]
        if missing:
            raise RuntimeError("Original insertion coordinate dependencies are missing: " + ", ".join(missing))
        # Original archived coordinate imports use these global module names.
        # Keep their temporary resolution isolated from the rest of the runtime.
        with _SOURCE_LOCK:
            saved = {name: sys.modules.get(name) for name in ("prepare", "corrected_replay")}
            try:
                for name in ("prepare", "corrected_replay"):
                    module = _module(Path(status[name + ".py"]), name)
                    sys.modules[name] = module
                module = _module(self.coordinate_source, "_cyclo_insertion_coordinates")
                p = self.checkpoint
                self.coordinates = module.RelativePalmCodec(self.urdf, p["rotation_reference"].numpy(), p.get("tool_in_palm"))
                self.coordinates.kin = _PreparedKinematics(self.coordinates.kin)
                self.coordinates.right.fk_jacobian = _prepared_jacobian(self.coordinates.right)
            finally:
                for name, value in saved.items():
                    if value is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = value

    @torch.inference_mode()
    def codes(self, state, previous, elapsed, relative_context):
        x = self.feature(None, state, previous, elapsed)[self.columns]
        x = np.r_[x, relative_context].astype(np.float32)
        if self.checkpoint.get("time_fourier"):
            x = np.r_[x, self.time_features(elapsed)].astype(np.float32)
        if x.shape != self.mean.shape or not np.isfinite(x).all():
            raise ValueError("Invalid anchor feature shape/values")
        normalized = ((x - self.mean) / self.std).clip(-10, 10)
        output = self.actor(torch.from_numpy(normalized)[None])[0].numpy().reshape(10, 7)
        return (self.checkpoint["action_center"].numpy() + self.checkpoint["action_scale"].numpy() * output)[:1]

    def act(self, state, previous, elapsed):
        if self.coordinates is None:
            self.prepare_coordinates()
        codes = self.codes(state, previous, elapsed, self.coordinates.context(state))
        return self.coordinates.decode(state, previous, codes).astype(np.float32)

    def validate_command(self, command):
        if self.coordinates is None:
            self.prepare_coordinates()
        lower = np.asarray(self.coordinates.right.lower)
        upper = np.asarray(self.coordinates.right.upper)
        if np.any(command < lower - 1e-6) or np.any(command > upper + 1e-6):
            raise ValueError("Insertion command exceeds the checkpoint URDF joint limits")


class InsertionStepController:
    """One acknowledged-command step; the left arm and both grippers hold."""
    def __init__(self, anchor, feedback, residual_scale=.0005):
        self.anchor = anchor
        self.feedback = feedback
        self.residual_scale = residual_scale
        self.initial = None
        self.frame = 0
        self.residual = None
        self.residual_frame = None

    def reset(self, measured):
        q = np.asarray(measured, dtype=np.float32)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("Reset requires sixteen finite measured joints")
        self.initial = q.copy()
        self.frame = 0
        self.residual = self.residual_frame = None
        self.feedback.reset()

    def set_residual(self, residual):
        residual = np.asarray(residual, dtype=np.float32)
        if self.initial is None or residual.shape != (7,) or not np.isfinite(residual).all() or np.max(np.abs(residual)) > self.residual_scale:
            raise ValueError("Invalid insertion residual or controller not reset")
        if self.frame % 10:
            raise ValueError("Insertion residual may only update at a chunk boundary")
        self.residual = residual.copy()
        self.residual_frame = self.frame

    def step(self, measured, previous_executed, *, frame):
        q = np.asarray(measured, dtype=np.float32)
        previous = np.asarray(previous_executed, dtype=np.float64)
        if self.initial is None or q.shape != (16,) or previous.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(previous).all():
            raise ValueError("Step requires reset, measured joints, and executed right-arm command feedback")
        if isinstance(frame, bool) or not isinstance(frame, int) or frame != self.frame:
            raise ValueError("Insertion requires consecutive 15 Hz frame numbers")
        # A mode change/reset captures the current left-arm pose. If that pose
        # subsequently changes unexpectedly, reject rather than pull it back
        # abruptly to an old hold target.
        if np.max(np.abs(q[:7] - self.initial[:7])) > .02:
            raise ValueError("Left-arm hold deviation exceeds .02 rad; reset from current joints")
        if self.residual_frame is None or not 0 <= frame - self.residual_frame < 10:
            raise ValueError("Insertion residual expired; obtain fresh features at this chunk boundary")
        # Transactional feedback state: failures must not consume a frame.
        feedback = deepcopy(self.feedback)
        proposal = np.asarray(self.anchor.act(q, previous, frame / 15), dtype=np.float32)
        if proposal.shape != (1, 7) or not np.isfinite(proposal).all():
            raise ValueError("Anchor must return a finite 1x7 joint proposal")
        proposal = proposal + self.residual[None]
        right = feedback.apply(previous, proposal, frame / 15)[0]
        # The archived IK decoder bounds anchor increments to .04 rad. Include
        # residual and acknowledged bias margins and reject violations, not clip.
        if np.max(np.abs(right.astype(np.float64) - previous)) > .045:
            raise ValueError("Insertion command increment exceeds .045 rad")
        validator = getattr(self.anchor, "validate_command", None)
        if callable(validator):
            validator(right)
        command = self.initial.copy()
        command[8:15] = right
        self.feedback = feedback
        self.frame += 1
        return command


class InsertionRLTInferenceAdapter(GR00TRLTInferenceAdapter):
    requires_step_execution = True

    @classmethod
    def load_validated(cls, policy, shadow, bundle, provenance):
        request = validate_insertion_bundle(bundle, shadow, provenance)
        adapter = cls(policy, shadow, bundle)
        adapter.insertion_request = request
        adapter.anchor = FrozenInsertionAnchor(bundle.root)
        path = _file(bundle.root, "command_feedback.py", request["execution_extension"]["postprocessor_source_sha256"])
        feedback = _module(path, "_cyclo_insertion_feedback").CommandFeedbackCorrection(**request["execution_extension"]["parameters"])
        adapter.step_controller = InsertionStepController(adapter.anchor, feedback)
        codec = request["controller_extension"]["action_codec"]
        adapter.state_center = np.asarray(codec["state_center"], dtype=np.float32)
        adapter.state_scale = np.asarray(codec["state_scale"], dtype=np.float32)
        adapter._groot_checkpoint_fingerprint = provenance.checkpoint_fingerprint
        adapter.recording_identity = {"actor_sha256": file_sha256(bundle.actor), "groot_sha256": provenance.weight_fingerprint, "rl_token_artifact_fingerprint": shadow.spec.rl_token_artifact_fingerprint, "anchor_sha256": file_sha256(bundle.root / "round03/actor.pt"), "action_codec_id": CODEC}
        return adapter

    def execution_status(self):
        dependencies = self.anchor.dependency_status()
        return {"codec": CODEC, "execution_mode": "acknowledged_per_frame", "control_hz": 15, "chunk_consumer_compatible": False, "coordinate_dependencies": dependencies, "coordinate_dependencies_present": all(dependencies.values()), "left_arm_policy": "hold sixteen-joint reset state except right arm joints 1..7", "executed_command_feedback_required": True, "existing_service_step_transport_available": True, "service_transport": "insertion_features_to_main_local_executor", "simulation_reset": "recorded insertion joint state, virtual actuator only", "physical_entry": "fresh measured insertion grasp/joints, within six normalized state units", "physical_right_step_limit_rad": .015}

    def async_training_status(self):
        return {**super().async_training_status(), "execution": self.execution_status()}

    def reset_execution(self, measured):
        with self._policy_request_lock:
            self.step_controller.reset(measured)

    @torch.inference_mode()
    def update_residual_from_features(self, z_rl, measured, reference_actions):
        with self._policy_request_lock:
            measured = np.asarray(measured, dtype=np.float32)
            if measured.shape != (16,) or not np.isfinite(measured).all():
                raise ValueError("Expected sixteen finite measured joints")
            parameter = next(self.shadow_policy.actor.parameters())
            z = torch.as_tensor(z_rl, device=parameter.device, dtype=parameter.dtype)
            reference = torch.as_tensor(reference_actions, device=parameter.device, dtype=parameter.dtype)
            if z.shape != (1, self.spec.rl_token_dim) or reference.shape not in ((1, 10, 16), (1, 32, 16)):
                raise ValueError("Expected cached 1x2048 features and a 1x10x16 or 1x32x16 normalized VLA reference")
            proprio = torch.as_tensor(((measured - self.state_center) / self.state_scale)[None], device=parameter.device, dtype=parameter.dtype)
            raw = self.shadow_policy.actor(z, proprio, reference[:, :10])
            residual = (torch.tanh(raw[0, 0, 8:15]) * .0005).cpu().numpy()
            self.step_controller.set_residual(residual)
            return residual.copy()

    def get_action_step(self, measured, previous_executed, *, frame):
        with self._policy_request_lock:
            return self.step_controller.step(measured, previous_executed, frame=frame)

    @torch.inference_mode()
    def get_frozen_context(self, observation, *, committed_action_prefix, delay_steps, action_horizon):
        """Export frozen features to the local 15 Hz command executor.

        The actor is evaluated there using current measured joints at the
        chunk boundary. These arrays are never absolute joint commands.
        """
        with self._policy_request_lock:
            self.require_tt_rtc_capability()
            if action_horizon != 32 or not 0 <= delay_steps <= 6:
                raise ValueError("Invalid insertion GR00T context timing")
            prefix = np.asarray(committed_action_prefix, dtype=np.float32)
            if prefix.shape != (1, delay_steps, 16) or not np.isfinite(prefix).all():
                raise ValueError("Invalid insertion committed prefix")
            _, info = self.policy.get_action_tt_rtc(
                observation, committed_action_prefix=prefix, delay_steps=delay_steps,
                action_horizon=action_horizon, return_rlt_context=True,
            )
            tokens, valid, image, _, reference, _ = self._validate_tt_rtc_rlt_context(
                info.get('tt_rtc_rlt_context'), delay_steps=delay_steps,
            )
            z = self.shadow_policy.encoder(tokens, valid, image)
            selected = reference[:, delay_steps:delay_steps + 10]
            return z.detach().float().cpu().numpy(), selected.detach().float().cpu().numpy()

    def _chunk_error(self):
        raise RuntimeError("Insertion residual bundle requires the insertion_features service route and local 15 Hz get_action_step executor; direct absolute-joint chunk decoding is unsupported. Status: " + str(self.execution_status()))

    def get_action(self, *args, **kwargs):
        self._chunk_error()

    def get_action_tt_rtc(self, *args, **kwargs):
        self._chunk_error()

    def set_async_training(self, enabled, **kwargs):
        if enabled:
            raise ValueError("Insertion residual actor requires its original projected actor/critic training objective; ordinary Async RL is incompatible")
        return super().set_async_training(False, **kwargs)
