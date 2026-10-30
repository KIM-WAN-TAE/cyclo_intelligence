#!/usr/bin/env python3

import json
import numpy as np
import torch

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from scripts.deployment.export_onnx_n1d7 import DiTInputCapture
from scripts.deployment.standalone_inference_script import TensorRTDiTWrapper

from runtime.inference_engine import GR00TInference
from runtime.tt_rtc import load_tt_rtc_capability


MODEL_PATH = "/workspace/model/groot/Dongkkka/Drill_30_60k"
ENGINE_PATH = f"{MODEL_PATH}/dit_model_tt_rtc_bf16.trt"


def main() -> None:
    inference = GR00TInference()
    try:
        inference._sync_hf_token_for_gated_backbones()
        inference.policy = Gr00tPolicy(
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            model_path=MODEL_PATH,
            device="cuda",
        )
        capability = load_tt_rtc_capability(MODEL_PATH)
        inference._validate_loaded_tt_rtc_policy(capability)
        inference.init_policy_info()
        observation = inference.build_synthetic_observation("Drill into the screw")
        if observation.get("success") is False:
            raise RuntimeError(observation.get("message") or "synthetic observation failed")

        capture = DiTInputCapture()
        module = inference.policy.model.action_head.model.eval()
        hook = module.register_forward_pre_hook(capture.hook_fn, with_kwargs=True)
        try:
            with torch.inference_mode():
                inference.policy.get_action_tt_rtc(
                    observation,
                    delay_steps=6,
                    action_horizon=20,
                    committed_action_prefix=np.zeros((1, 6, 16), dtype=np.float32),
                )
        finally:
            hook.remove()
        if not capture.captured:
            raise RuntimeError("failed to capture TT-RTC DiT inputs")

        sa_embs = capture.sa_embs.cuda()
        vl_embs = capture.vl_embs.cuda()
        timestep = capture.timestep.cuda()
        image_mask = capture.image_mask.cuda()
        backbone_attention_mask = capture.backbone_attention_mask.cuda()
        with torch.inference_mode():
            pytorch_output = module(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timestep,
                image_mask=image_mask,
                encoder_attention_mask=backbone_attention_mask,
                backbone_attention_mask=backbone_attention_mask,
                return_all_hidden_states=False,
            )
            if isinstance(pytorch_output, (tuple, list)):
                pytorch_output = pytorch_output[0]
            tensorrt_output = TensorRTDiTWrapper(ENGINE_PATH)(
                sa_embs,
                vl_embs,
                timestep,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
            torch.cuda.synchronize()

        pytorch_float = pytorch_output.float().flatten()
        tensorrt_float = tensorrt_output.float().flatten()
        difference = (pytorch_float - tensorrt_float).abs()
        result = {
            "shape": list(pytorch_output.shape),
            "cosine_similarity": torch.nn.functional.cosine_similarity(
                pytorch_float.unsqueeze(0), tensorrt_float.unsqueeze(0)
            ).item(),
            "mean_absolute_error": difference.mean().item(),
            "max_absolute_error": difference.max().item(),
        }
        print(json.dumps(result, sort_keys=True))
    finally:
        inference.cleanup()


if __name__ == "__main__":
    main()
