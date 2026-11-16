"""Actor twin-Q selection, gradient routing, and checkpoint compatibility."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from cyclo_brain.algorithm.rl.rlt import RLTStage2Config, RLTStage2Run
from cyclo_brain.algorithm.rl.rlt.stage2 import stage2_config_payload
from cyclo_brain.algorithm.rl.tests.test_rlt_stage2_core import _run, _batch


class ActorMinQTests(unittest.TestCase):
    def test_actor_uses_per_sample_minimum_and_its_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _run(Path(tmp), action_dim=16)
            learner = run.learner
            learner.config = replace(
                learner.config, actor_q_aggregation="min",
                policy_constraint_weight=0.0, critic_updates_per_actor=1,
            )
            with torch.no_grad():
                for parameter in learner.actor.parameters():
                    parameter.zero_()
                learner.actor.fixed_standard_deviation.zero_()
            batch = _batch(run)
            learner.update_critic(batch)
            captured = []

            def first(z, state, actions):
                actions.retain_grad()
                captured.append(actions)
                return actions.mean((1, 2))[:, None] + actions.new_tensor([[-10.], [10.], [-10.]])

            def second(z, state, actions):
                return -actions.mean((1, 2))[:, None] + actions.new_tensor([[10.], [-10.], [10.]])

            with patch.object(learner.critic.q1, "forward", side_effect=first), patch.object(
                learner.critic.q2, "forward", side_effect=second
            ):
                update = learner.finish_update()

            self.assertTrue(update.actor_updated)
            self.assertAlmostEqual(update.actor_negative_q, 10.0, places=6)
            self.assertAlmostEqual(update.actor_loss, 10.0, places=6)
            gradient = captured[0].grad
            self.assertTrue((gradient[0] < 0).all())
            self.assertTrue((gradient[1] > 0).all())
            self.assertTrue((gradient[2] < 0).all())
            self.assertTrue(all(p.grad is None for p in learner.critic.parameters()))

    def test_min_mode_survives_bundle_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _run(root, action_dim=16)
            run.learner.config = replace(run.learner.config, actor_q_aggregation="min")
            bundle = run.save(root / "min_bundle")
            restored = RLTStage2Run.resume(bundle, expected_replay_root=root / "replay_cache")
            self.assertEqual(restored.learner.config.actor_q_aggregation, "min")
            batch = _batch(run)
            for _ in range(2):
                self.assertEqual(run.learner.update(batch), restored.learner.update(batch))

    def test_legacy_contract_and_invalid_mode(self):
        config = RLTStage2Config()
        payload = stage2_config_payload(config)
        self.assertNotIn("actor_q_aggregation", payload)
        self.assertEqual(RLTStage2Config(**payload).actor_q_aggregation, "q1")
        with self.assertRaisesRegex(ValueError, "actor_q_aggregation"):
            RLTStage2Config(actor_q_aggregation="average")
