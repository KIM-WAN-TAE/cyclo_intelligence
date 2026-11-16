"""Replay the frozen TT-RTC velocity network, including its input/output layers.

Capture at LOAD on the inference stream. The sampler, random noise, prefix
clamping, and integration remain upstream. A private TensorRT context keeps
the captured addresses immutable; other shapes/streams use the eager path.
"""
import copy
import logging
from types import SimpleNamespace

import torch


class TTVelocityCudaGraph:
    def __init__(self, head, runner, make_forward):
        self.head = head
        self.original = head._predict_tt_rtc_velocity
        self.runner = runner
        self.make_forward = make_forward
        self.enabled = True
        self.graph = None
        self.graph_runner = None
        self.inputs = None
        self.output = None
        self.signature = None
        self.stream_id = None
        self.replay_count = 0
        self.fallback_count = 0

    @staticmethod
    def _signature(values):
        return tuple((tuple(v.shape), v.dtype, v.device) for v in values)

    def _invoke(self, values):
        vl, state, actions, embodiment, action_times, dit_times, image, valid = values
        return self.original(
            vl_embeds=vl, state_features=state, actions=actions,
            embodiment_id=embodiment, action_time_codes=action_times,
            dit_time_codes=dit_times,
            backbone_output=SimpleNamespace(image_mask=image, backbone_attention_mask=valid),
        )

    @torch.no_grad()
    def prepare(self):
        """Warm up without sensor reads or robot publication, before READY."""
        stream = torch.cuda.current_stream(self.runner.device)
        if stream.cuda_stream == 0 or self.head.training:
            return False
        old_forward = self.head.model.forward
        try:
            sa = tuple(self.runner.engine.get_tensor_shape('sa_embs'))
            vl = tuple(self.runner.engine.get_tensor_profile_shape('vl_embs', 0)[1])
            # This installer serves the frozen BF16 N1.7 TT-RTC engine only.
            if str(self.runner.engine.get_tensor_dtype('sa_embs')).split('.')[-1] != 'BF16':
                return False
            shapes = [
                (vl, torch.bfloat16),
                ((sa[0], sa[1] - self.head.action_horizon, sa[2]), torch.bfloat16),
                ((sa[0], self.head.action_horizon, self.head.action_dim), torch.bfloat16),
                ((sa[0],), torch.int64),
                ((sa[0], self.head.action_horizon), torch.int64),
                (sa[:2], torch.int64), (vl[:2], torch.bool), (vl[:2], torch.bool),
            ]
            inputs = [torch.ones(shape, dtype=dtype, device=f'cuda:{self.runner.device}')
                      for shape, dtype in shapes]
            graph_runner = copy.copy(self.runner)
            graph_runner.context = self.runner.engine.create_execution_context()
            if graph_runner.context is None:
                raise RuntimeError('Cannot create CUDA graph execution context')
            self.head.model.forward = self.make_forward(graph_runner)
            self._invoke(inputs)  # Flush TensorRT shape updates before capture.
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self._invoke(inputs)
            self.graph_runner = graph_runner
            self.inputs = inputs
            self.output = output
            self.signature = self._signature(inputs)
            self.stream_id = stream.cuda_stream
            self.graph = graph
            logging.getLogger(__name__).info(
                'TT-RTC velocity CUDA graph prepared: %s', [tuple(v.shape) for v in inputs])
            return True
        except (RuntimeError, KeyError, ValueError) as error:
            logging.getLogger(__name__).warning(
                'TT-RTC velocity CUDA graph unavailable; using eager path: %s', error)
            return False
        finally:
            self.head.model.forward = old_forward

    def __call__(self, *, vl_embeds, state_features, actions, embodiment_id,
                 backbone_output, action_time_codes, dit_time_codes):
        values = (vl_embeds, state_features, actions, embodiment_id,
                  action_time_codes, dit_time_codes,
                  backbone_output.image_mask, backbone_output.backbone_attention_mask)
        if (not self.enabled or self.graph is None or self.head.training
                or torch.is_grad_enabled()
                or not all(isinstance(v, torch.Tensor) and v.is_cuda for v in values)
                or self._signature(values) != self.signature
                or torch.cuda.current_stream(actions.device).cuda_stream != self.stream_id):
            self.fallback_count += 1
            return self.original(
                vl_embeds=vl_embeds, state_features=state_features, actions=actions,
                embodiment_id=embodiment_id, backbone_output=backbone_output,
                action_time_codes=action_time_codes, dit_time_codes=dit_time_codes,
            )
        for target, value in zip(self.inputs, values):
            target.copy_(value)
        self.graph.replay()
        self.replay_count += 1
        # A later denoising step must not overwrite an earlier returned tensor.
        return self.output.clone()
