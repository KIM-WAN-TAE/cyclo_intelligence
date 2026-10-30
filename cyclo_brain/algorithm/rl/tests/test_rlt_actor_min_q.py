"""Check that Actor gradients follow whichever critic has the lower value."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from cyclo_brain.algorithm.rl.tests.test_rlt_stage2_core import _batch, _run


class _ActionScore(nn.Module):
    def __init__(self, slope, bias):
        super().__init__()
        self.slope = nn.Parameter(torch.tensor(float(slope)))
        self.bias = nn.Parameter(torch.tensor(float(bias)))

    def forward(self, z_rl, proprio, actions):
        return self.slope * actions.flatten(1).mean(1, keepdim=True) + self.bias


class _OpposingCritics(nn.Module):
    def __init__(self, q1_bias, q2_bias):
        super().__init__()
        self.q1 = _ActionScore(1, q1_bias)
        self.q2 = _ActionScore(-1, q2_bias)

    def forward(self, z_rl, proprio, actions):
        return self.q1(z_rl, proprio, actions), self.q2(z_rl, proprio, actions)


class RLTActorMinimumQTests(unittest.TestCase):
    def test_nonfinite_q2_cannot_be_hidden_by_a_finite_q1(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _run(Path(tmp), action_dim=16)
            learner, batch = run.learner, _batch(run)
            learner.update(batch)
            learner.update_critic(batch)
            before = deepcopy(learner.actor.state_dict())
            with patch.object(learner.critic.q2, 'forward',
                              return_value=torch.full((batch.batch_size, 1), float('inf'))):
                with patch.object(learner.actor_optimizer, 'step') as step:
                    with self.assertRaisesRegex(FloatingPointError, 'actor loss.*before optimizer'):
                        learner.finish_update()
                    step.assert_not_called()
            for key, value in before.items():
                torch.testing.assert_close(learner.actor.state_dict()[key], value,
                                           rtol=0, atol=0)

    def test_actor_gradient_uses_lower_critic_without_changing_critic_weights(self):
        # The two critics recommend opposite changes. Always using either
        # Q1 or Q2 must fail one case; averaging their gradients cancels out.
        for q1_bias, q2_bias, expected_direction in [(2, -2, -1), (-2, 2, 1)]:
            with self.subTest(q1_bias=q1_bias, q2_bias=q2_bias):
                with tempfile.TemporaryDirectory() as tmp:
                    run = _run(Path(tmp), action_dim=16)
                    learner = run.learner
                    learner.config = replace(learner.config,
                        policy_constraint_weight=0.0,
                        reference_dropout_probability=0.0,
                        critic_updates_per_actor=1)
                    learner.critic = _OpposingCritics(q1_bias, q2_bias)
                    learner.critic_target = deepcopy(learner.critic)
                    before = deepcopy(learner.critic.state_dict())
                    with torch.no_grad():
                        for parameter in learner.actor.parameters():
                            parameter.zero_()
                        learner.actor.fixed_standard_deviation.zero_()
                    # Isolate finish_update: Critic was already updated and is
                    # now frozen while gradients flow through actions only.
                    run_batch = _batch(run)
                    learner._pending_update = (run_batch, 0.0, 0.0)
                    update = learner.finish_update()
                    after = learner.actor(run_batch.z_rl, run_batch.proprio,
                                          run_batch.reference_actions).mean().item()
                    self.assertTrue(update.actor_updated)
                    self.assertAlmostEqual(update.actor_negative_q, 2.0, places=6)
                    self.assertGreater(expected_direction * after, 0.0)
                    for key, value in before.items():
                        torch.testing.assert_close(learner.critic.state_dict()[key],
                                                   value, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
