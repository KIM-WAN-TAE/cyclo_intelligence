"""CPU contract and real action-head gradient checks; no pretrained model needed."""

import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers.feature_extraction_utils import BatchFeature

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
from gr00t.model.gr00t_n1d7.tt_rtc_training import make_tt_rtc_batch, postfix_loss


def inputs(batch=7):
    actions = torch.zeros(batch, 40, 132)
    actions[:, :32, :16] = torch.randn(batch, 32, 16)
    mask = torch.zeros_like(actions, dtype=torch.bool)
    mask[:, :32, :16] = True
    return actions, mask


def small_config(alternate=False):
    return Gr00tN1d7Config(
        backbone_embedding_dim=64, hidden_size=64, input_embedding_dim=64,
        max_state_dim=132, max_action_dim=132, action_horizon=40,
        max_num_embodiments=2, max_seq_len=64, state_dropout_prob=0.0,
        use_alternate_vl_dit=alternate, attend_text_every_n_blocks=2,
        training_time_rtc=True, training_time_rtc_enabled=True,
        training_time_rtc_max_delay_steps=6,
        diffusion_model_cfg={"positional_embeddings": None, "num_layers": 2,
                             "num_attention_heads": 2, "attention_head_dim": 32,
                             "norm_type": "ada_norm", "dropout": 0.0,
                             "final_dropout": False, "output_dim": 64,
                             "interleave_self_attention": True},
    )


def features(batch=2):
    return BatchFeature({"backbone_features": torch.randn(batch, 8, 64),
                         "backbone_attention_mask": torch.ones(batch, 8, dtype=torch.bool),
                         "image_mask": torch.tensor([[True] * 4 + [False] * 4] * batch)})


class TrainingContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261015)

    def test_all_delays_clean_prefix_and_token_times(self):
        actions, valid = inputs()
        delays = torch.arange(7)
        noise = torch.randn_like(actions)
        tau = torch.full((7,), 0.25)
        b = make_tt_rtc_batch(actions, valid, tau, delays=delays, noise=noise)
        for row, delay in enumerate(delays.tolist()):
            self.assertEqual(b["postfix_valid"][row].sum().item(), (32 - delay) * 16)
            torch.testing.assert_close(b["noisy"][row, :delay], actions[row, :delay])
            torch.testing.assert_close(b["noisy"][row, delay:],
                                       (0.75 * noise + 0.25 * actions)[row, delay:])
            self.assertTrue((b["action_codes"][row, :delay] == 1000).all())
            self.assertTrue((b["action_codes"][row, delay:] == 250).all())
        self.assertEqual(b["dit_codes"].shape, (7, 41))
        self.assertTrue((b["dit_codes"][:, 0] == 250).all())
        torch.testing.assert_close(b["target_velocity"], actions - noise)

    def test_prefix_and_padding_have_zero_direct_gradient(self):
        actions, valid = inputs()
        b = make_tt_rtc_batch(actions, valid, torch.full((7,), 0.5), delays=torch.arange(7))
        prediction = torch.zeros_like(actions, requires_grad=True)
        loss, _ = postfix_loss(prediction, b["target_velocity"], b["postfix_valid"])
        expected = b["target_velocity"][b["postfix_valid"]].square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(prediction.grad[~b["postfix_valid"]].count_nonzero().item(), 0)
        self.assertGreater(prediction.grad[b["postfix_valid"]].abs().sum().item(), 0)

    def test_invalid_profile_rejected(self):
        actions, valid = inputs()
        valid[:, 31] = False
        with self.assertRaisesRegex(ValueError, "exactly 32x16"):
            make_tt_rtc_batch(actions, valid, torch.full((7,), 0.5))

    def test_config_roundtrip_keeps_training_and_runtime_fields(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as folder:
            c.save_pretrained(folder)
            saved = Gr00tN1d7Config.from_pretrained(folder)
        for key in ("training_time_rtc", "training_time_rtc_enabled",
                    "tt_rtc_logical_action_horizon", "tt_rtc_logical_action_dim",
                    "tt_rtc_min_postfix_steps", "training_time_rtc_max_delay_steps"):
            self.assertEqual(getattr(c, key), getattr(saved, key))
            self.assertIn(key, saved.to_filtered_dict())

    def test_real_heads_forward_backward_and_weight_compatibility(self):
        for alternate in (False, True):
            with self.subTest(alternate=alternate):
                cfg = small_config(alternate)
                head = Gr00tN1d7ActionHead(cfg).train()
                native_cfg = small_config(alternate)
                native_cfg.training_time_rtc_enabled = False
                native = Gr00tN1d7ActionHead(native_cfg)
                native.load_state_dict(head.state_dict(), strict=True)
                actions, mask = inputs(2)
                action_input = BatchFeature({"state": torch.randn(2, 1, 132),
                                             "action": actions, "action_mask": mask,
                                             "embodiment_id": torch.zeros(2, dtype=torch.long)})
                output = head(features(), action_input)
                self.assertTrue(torch.isfinite(output["loss"]))
                output["loss"].backward()
                for module in (head.model, head.action_encoder, head.action_decoder, head.state_encoder):
                    magnitude = sum(p.grad.abs().sum().item() for p in module.parameters()
                                    if p.grad is not None)
                    self.assertGreater(magnitude, 0)

    def test_delay_zero_matches_native_training_loss(self):
        head = Gr00tN1d7ActionHead(small_config()).eval()
        actions, mask = inputs(2)
        inp = BatchFeature({"state": torch.randn(2, 1, 132), "action": actions,
                            "action_mask": mask, "embodiment_id": torch.zeros(2, dtype=torch.long)})
        f = features()
        noise = torch.randn_like(actions)
        tau = torch.tensor([0.25, 0.75])
        with patch.object(head, "sample_time", return_value=tau), \
             patch("torch.randn_like", return_value=noise), \
             patch("torch.randint", return_value=torch.zeros(2, dtype=torch.long)):
            tt_loss = head(BatchFeature(dict(f)), BatchFeature(dict(inp)))["loss"]
        head.config.training_time_rtc_enabled = False
        with patch.object(head, "sample_time", return_value=tau), \
             patch("torch.randn", return_value=noise):
            native_loss = head(BatchFeature(dict(f)), BatchFeature(dict(inp)))["loss"]
        torch.testing.assert_close(tt_loss, native_loss, rtol=1e-5, atol=1e-6)

    def test_postfix_prediction_depends_on_clean_prefix(self):
        head = Gr00tN1d7ActionHead(small_config(True)).eval()
        actions, mask = inputs(2)
        b = make_tt_rtc_batch(actions, mask, torch.full((2,), 0.5),
                              delays=torch.full((2,), 6, dtype=torch.long))
        noisy = b["noisy"].detach().requires_grad_(True)
        f = features()
        pred = head._predict_tt_rtc_velocity(
            vl_embeds=f.backbone_features, state_features=torch.randn(2, 1, 64),
            actions=noisy, embodiment_id=torch.zeros(2, dtype=torch.long),
            backbone_output=f, action_time_codes=b["action_codes"],
            dit_time_codes=b["dit_codes"])
        pred[:, 6:32, :16].sum().backward()
        self.assertGreater(noisy.grad[:, :6, :16].abs().sum().item(), 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
