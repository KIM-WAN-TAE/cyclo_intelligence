"""All-interval return construction, migration, and actual learner integration."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from unittest.mock import Mock
import sys

import torch

from cyclo_brain.algorithm.rl.tests.test_rlt_stage2_core import _run
from cyclo_brain.algorithm.rl.rlt import RLTStage2Run
from cyclo_brain.policy.groot.runtime import rlt_stage2_training_cli as cli
from cyclo_brain.policy.groot.runtime.rlt_saved_replay import load_saved_replay, tt_replay_cache
from cyclo_brain.policy.groot.runtime.rlt_stage2_dataset import RLTStage2FeatureReplay
from cyclo_brain.policy.groot.runtime.rlt_tt_rtc_transition_replay import (
    REWARD_CONTRACT, as_discounted_terminal_return_replay, build_tt_rtc_transition_replay,
)


class TTReturnReplayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        seed = self.root / 'stage1' / 'artifacts'
        seed.mkdir(parents=True)
        self.run = _run(seed, action_dim=16)
        self.dataset = self.root / 'dataset'
        self.dataset.mkdir()

    def actor(self):
        rows = []
        for episode, (length, success) in enumerate([(40, True), (33, False)]):
            for t in range(length - 15):
                rows.append(dict(dataset_root=str(self.dataset), episode_index=episode,
                    observation_frame_index=t, start_frame_index=t, prefix_start_frame_index=t,
                    action_start_frame_index=t+6, action_stop_frame_index=t+16,
                    episode_length=length, episode_success=success, action_sources=['human']*10))
        n = len(rows)
        g = torch.Generator().manual_seed(19)
        tensors = dict(z_rl=torch.randn(n,8,generator=g), proprio=torch.randn(n,16,generator=g),
            reference_actions=torch.randn(n,10,16,generator=g), executed_actions=torch.randn(n,10,16,generator=g),
            committed_prefix=torch.randn(n,6,16,generator=g), imitation_mask=torch.ones(n,10,dtype=torch.bool))
        metadata=json.loads((self.run.replay_root/'manifest.json').read_text())['metadata']
        metadata.update(replay_role='tt_rtc_actor/v1',prefix_length=6,
            reward_contract='not_applicable_actor_warmup/v1',row_provenance=rows,
            dataset_roots=[str(self.dataset)], transition_count=n,
            success_episode_count=1,failure_episode_count=1,episode_count=2,usable_episode_count=2,
            config=dict(chunk_length=10,prefix_length=6,stride=1,expected_fps=15.0))
        return RLTStage2FeatureReplay(self.run.learner.spec,tensors,metadata=metadata)

    def legacy(self):
        replay=as_discounted_terminal_return_replay(self.actor())
        metadata=deepcopy(replay.metadata)
        metadata['reward_contract']='tt_rtc_decision_td_with_observed_terminal_return/v1'
        metadata['config'].pop('return_target')
        tensors={k:v.clone() for k,v in replay.tensors.items()}
        for i,row in enumerate(metadata['row_provenance']):
            if row['observation_frame_index']+10 <= row['episode_length']-16:
                tensors['reward'][i]=0
                tensors['bootstrap_discount'][i]=.99**10
        return RLTStage2FeatureReplay(replay.spec,tensors,metadata=metadata)

    def test_all_success_windows_receive_exact_return_and_failures_zero(self):
        actor=self.actor()
        before={k:v.clone() for k,v in actor.tensors.items()}
        replay=build_tt_rtc_transition_replay(actor,output_root=self.root/'returns')
        self.assertEqual(replay.metadata['reward_contract'],REWARD_CONTRACT)
        self.assertEqual(replay.metadata['terminal_return_count'],43)
        self.assertEqual(int((replay.tensors['reward']>0).sum()),25)
        self.assertEqual(float(replay.tensors['bootstrap_discount'].abs().sum()),0)
        for i,row in enumerate(replay.metadata['row_provenance']):
            expected=float(row['episode_success'])*.99**(row['episode_length']-row['observation_frame_index']-1)
            self.assertAlmostEqual(float(replay.tensors['reward'][i]),expected,places=6)
            self.assertEqual(row['target_end_frame_index'],row['episode_length'])
        self.assertEqual(replay.metadata['row_provenance'][0]['next_observation_frame_index'],10)
        self.assertEqual(replay.metadata['row_provenance'][0]['elapsed_steps'],40)
        for k in before: self.assertTrue(torch.equal(before[k],actor.tensors[k]))
        self.assertNotIn('reward',actor.tensors)

    def test_discount_one_and_legacy_conversion_are_idempotent(self):
        legacy=self.legacy()
        original=legacy.tensors['reward'].clone()
        converted=as_discounted_terminal_return_replay(legacy)
        again=as_discounted_terminal_return_replay(converted)
        self.assertTrue(torch.equal(converted.tensors['reward'],again.tensors['reward']))
        self.assertTrue(torch.equal(original,legacy.tensors['reward']))
        undiscounted=as_discounted_terminal_return_replay(self.actor(),discount=1)
        self.assertTrue(torch.equal(undiscounted.tensors['reward'][:25],torch.ones(25,1)))
        self.assertTrue(torch.equal(undiscounted.tensors['reward'][25:],torch.zeros(18,1)))

    def test_rejects_missing_inconsistent_and_synthetic_recording_provenance(self):
        for mutation, message in [
            (lambda m:m['row_provenance'][0].update(episode_length=41),'episode length'),
            (lambda m:m['row_provenance'][1].update(observation_frame_index=0,action_start_frame_index=6,action_stop_frame_index=16),'Duplicate'),
            (lambda m:m['row_provenance'][0].update(synthetic_hold=True),'synthetic'),
            (lambda m:m.update(terminal_hold_policy='successful_final_action_hold/v1'),'Terminal-hold'),
            (lambda m:m['row_provenance'][0].update(episode_success=False),'outcomes'),
        ]:
            with self.subTest(message=message):
                actor=self.actor(); mutation(actor.metadata)
                with self.assertRaisesRegex(ValueError,message):as_discounted_terminal_return_replay(actor)
        for discount in [0,1.1,float('nan'),True,'0.99']:
            with self.assertRaisesRegex(ValueError,'discount'):
                as_discounted_terminal_return_replay(self.actor(),discount=discount)

    def test_direct_targets_skip_next_policy_and_reject_double_counting(self):
        replay=as_discounted_terminal_return_replay(self.actor())
        batch=replay.batch([0,25],device='cpu')
        self.assertEqual(batch.episode_success.tolist(),[True,False])
        learner=self.run.learner
        with patch.object(learner,'_sample_actor',side_effect=AssertionError('No bootstrap permitted')):
            target=learner.bellman_target(batch)
        self.assertTrue(torch.equal(target,batch.reward))
        with self.assertRaisesRegex(ValueError,'counted twice'):
            learner.bellman_target(replace(batch,bootstrap_discount=torch.full_like(batch.reward,.99**10)))
        invalid={k:v.clone() for k,v in replay.tensors.items()}; invalid['reward'][0]=0
        with self.assertRaisesRegex(ValueError,'return targets disagree'):
            RLTStage2FeatureReplay(replay.spec,invalid,metadata=replay.metadata)

    def test_loader_converts_legacy_and_actor_parent_without_mutation(self):
        actor=self.actor();actor.save(self.root/'parent/replay_cache')
        legacy=self.legacy();cache=self.dataset/'rlt/tt_rtc_transition_v1/replay_cache';legacy.save(cache)
        digest=(cache/'replay.pt').read_bytes()
        with patch('cyclo_brain.policy.groot.runtime.rlt_data_validation.verify_snapshots'):
            direct=load_saved_replay([self.dataset],spec=actor.spec,output_root=self.root/'direct',training_phase='rl')
            parent=load_saved_replay([self.dataset],spec=actor.spec,output_root=self.root/'from_parent',
                replay_bundle=self.root/'parent',training_phase='critic_warmup')
        self.assertEqual(direct.metadata['reward_contract'],REWARD_CONTRACT)
        self.assertTrue(torch.equal(direct.tensors['reward'],parent.tensors['reward']))
        self.assertEqual(digest,(cache/'replay.pt').read_bytes())
        self.assertIn('tt_rtc_return_v1',str(tt_replay_cache(self.dataset,'rl')))
        self.assertIn('tt_rtc_actor_v1',str(tt_replay_cache(self.dataset,'actor_warmup')))

    def test_three_cli_phases_save_resume_and_migrate_actor_parent(self):
        actor=self.actor();actor.save(tt_replay_cache(self.dataset,'actor_warmup'))
        checkpoint=self.root/'groot';checkpoint.mkdir()
        spec=actor.spec
        provenance=SimpleNamespace(checkpoint_fingerprint='a'*64,action_dim=16,reference_horizon=32,
            action_normalization_id=spec.action_normalization_id,action_codec_id=spec.action_codec_id)
        parent=None
        for phase in ['actor_warmup','critic_warmup','rl']:
            output=self.root/phase
            args=['--training-phase',phase,'--initialization-mode','new' if parent is None else 'resume',
                '--dataset-root',str(self.dataset),'--output-dir',str(output),'--job-id',phase,
                '--steps','3','--batch-size','4','--save-freq','2','--device','cpu']
            if parent is None:args+=['--groot-checkpoint',str(checkpoint),'--rl-token-encoder',str(self.run.encoder_artifact_path)]
            else:args+=['--rlt-bundle',str(parent)]
            with patch.object(cli,'build_groot_rlt_provenance',return_value=provenance), \
                    patch.object(cli,'_validate_encoder_checkpoint_identity'), \
                    patch.object(cli,'json_line'), \
                    patch('cyclo_brain.policy.groot.runtime.rlt_data_validation.verify_snapshots'), \
                    patch.object(cli,'_materialize',side_effect=AssertionError('No VLA extraction')):
                self.assertEqual(cli.run(cli.build_parser().parse_args(args)),0)
            restored=RLTStage2Run.resume(output)
            self.assertIn(phase,restored.learner.completed_phases)
            if phase!='actor_warmup':
                saved=RLTStage2FeatureReplay.load(output/'replay_cache',expected_spec=spec)
                self.assertEqual(saved.metadata['reward_contract'],REWARD_CONTRACT)
                self.assertTrue(torch.equal(saved.tensors['bootstrap_discount'],torch.zeros(43,1)))
            parent=output

    def test_normalized_critic_and_rl_accept_only_direct_returns_and_keep_fixed_outputs(self):
        import numpy as np
        from cyclo_brain.algorithm.rl.rlt import RLTStage2Learner
        from cyclo_brain.algorithm.rl.rlt.normalization import fit_normalization, active_joint_indices
        from cyclo_brain.model.common import RLT_ACTION_GROUP_NAMES
        names=[n for k,js in RLT_ACTION_GROUP_NAMES.items() if k!='odometry' for n in js]
        norm=fit_normalization(np.zeros((2,16)),np.ones((2,16)),joint_names=names,
            vla_lower=[-2.]*16,vla_upper=[2.]*16,source_fingerprint='a'*64)
        actor=self.actor()
        actor.metadata.update(mlp_normalization=norm,mlp_normalization_id=norm['fingerprint'])
        replay=as_discounted_terminal_return_replay(actor)
        batch=replay.batch([0,25],device='cpu')
        learner=RLTStage2Learner.create(replay.spec,replace(self.run.learner.config,mlp_normalization=norm),
            actor_hidden_dims=(16,16),critic_hidden_dims=(16,16))
        learner.completed_phases=['actor_warmup']
        learner.begin_phase('critic_warmup')
        with self.assertRaisesRegex(ValueError,'all-interval'):
            learner.update_phase(replace(batch,reward_contract=None))
        update=learner.update_phase(batch)
        self.assertAlmostEqual(update.target_mean,float(batch.reward.mean()),places=6)
        learner.complete_phase();learner.begin_phase('rl')
        learner.update_phase(batch)
        self.assertTrue(learner.update_phase(batch).actor_updated)
        actions=torch.randn(2,10,16)
        fixed=learner._normalized_fixed_actions(actions,batch.committed_prefix)
        torch.testing.assert_close(fixed[:,:,:7],batch.committed_prefix[:,-1,:7][:,None,:].expand(-1,10,-1))
        torch.testing.assert_close(fixed[:,:,active_joint_indices(norm)],actions[:,:,active_joint_indices(norm)])
        before=learner.completed_critic_updates
        with self.assertRaisesRegex(ValueError,'six-action prefix'):
            learner.update_phase(replace(batch,committed_prefix=None))
        self.assertEqual(before,learner.completed_critic_updates)

    def test_prepare_cli_reuses_legacy_features_without_loading_groot(self):
        from cyclo_brain.policy.groot.runtime import rlt_stage2_replay_cli as prepare
        legacy=self.legacy()
        old=self.dataset/'rlt/tt_rtc_transition_v1/replay_cache'
        legacy.save(old)
        original=(old/'replay.pt').read_bytes()
        checkpoint=self.root/'groot';checkpoint.mkdir()
        policy=Mock(side_effect=AssertionError('Saved inputs must not load GR00T'))
        modules={
            'gr00t':SimpleNamespace(), 'gr00t.data':SimpleNamespace(),
            'gr00t.data.embodiment_tags':SimpleNamespace(EmbodimentTag=SimpleNamespace(NEW_EMBODIMENT='test')),
            'gr00t.policy':SimpleNamespace(),
            'gr00t.policy.gr00t_policy':SimpleNamespace(Gr00tPolicy=policy),
        }
        args=prepare.build_parser().parse_args(['--dataset-root',str(self.dataset),
            '--groot-checkpoint',str(checkpoint),'--rl-token-encoder',str(self.run.encoder_artifact_path),
            '--replay-mode','tt_rtc_rl','--job-id','returns','--device','cpu'])
        with patch.dict(sys.modules,modules),patch.object(prepare,'json_line'), \
                patch.object(prepare,'build_groot_rlt_provenance'), \
                patch.object(prepare,'load_frozen_rl_token_encoder',return_value=SimpleNamespace(representation_contract={})), \
                patch.object(prepare,'validate_stage1_encoder_provenance'), \
                patch.object(prepare,'_spec_from_encoder',return_value=legacy.spec), \
                patch.object(prepare,'open_rlt_stage2_source'), \
                patch('cyclo_brain.policy.groot.runtime.rlt_data_validation.verify_snapshots'):
            self.assertEqual(prepare.run(args),0)
        policy.assert_not_called()
        replay=RLTStage2FeatureReplay.load(tt_replay_cache(self.dataset,'rl'))
        self.assertEqual(replay.metadata['reward_contract'],REWARD_CONTRACT)
        self.assertEqual(original,(old/'replay.pt').read_bytes())

    def test_explicit_successful_execution_warmup_preserves_vla_provenance(self):
        actor=self.actor()
        actor.tensors['imitation_mask'].zero_()
        for row in actor.metadata['row_provenance']:row['action_sources']=['vla']*10
        with self.assertRaisesRegex(ValueError,'no human'):
            cli._training_sample_pool(actor,training_phase='actor_warmup',actor_warmup_data_scope='success_only')
        pool,record=cli._training_sample_pool(actor,training_phase='actor_warmup',
            actor_warmup_data_scope='success_only',actor_warmup_target_source='successful_execution')
        self.assertEqual(pool,tuple(range(25)))
        self.assertEqual(record['target_source'],'successful_execution')
        learner=self.run.learner;learner.begin_phase('actor_warmup')
        learner.configure_actor_warmup_data(record)
        update=learner.update_phase(actor.batch([0,1],device='cpu'))
        self.assertGreater(update.actor_loss,0)
        self.assertEqual(learner.state_dict()['phase']['actor_warmup_data']['target_source'],'successful_execution')
        self.assertFalse(bool(actor.tensors['imitation_mask'].any()))
        self.assertEqual(actor.metadata['row_provenance'][0]['action_sources'],['vla']*10)
        with self.assertRaisesRegex(ValueError,'successful episodes only'):
            learner.update_phase(actor.batch([25],device='cpu'))
        with self.assertRaisesRegex(ValueError,'success-only'):
            cli._training_sample_pool(actor,training_phase='actor_warmup',actor_warmup_data_scope='all',
                actor_warmup_target_source='successful_execution')


if __name__=='__main__':unittest.main()
