import tempfile
import unittest
from pathlib import Path

import numpy as np

from k1_auto import recovery_rules as rules
from k1_auto.storage import write, sha, npz


def rollout(layout, sign, passed=False, stress=False, opened=True):
    scene=dict(split='train',placement=[layout,0,0,0])
    if stress:
        scene['disturbance']={}
    return dict(scene=scene,source=str(layout),seed=layout,parent='actor',sign=sign,
                parameter=[sign*.1],training_only=True,assisted=False,full_reset=True,
                opened=opened,separated=opened,steps=3100,caught_ml=71 if opened else 0,
                seat=1710 if passed else None,completion=passed,coupled=passed,stress=stress)


class RecoveryRules(unittest.TestCase):
    def test_spend_budget_on_reachable_phase_and_both_conditions(self):
        pairs=[(rollout(0,1,opened=False),rollout(0,-1,passed=True)),
               (rollout(1,1),rollout(1,-1,passed=True)),
               (rollout(2,1),rollout(2,-1,passed=True)),
               (rollout(3,1,passed=True,stress=True),rollout(3,-1,stress=True))]
        jobs=[dict(path=f'{i}_{r["sign"]}.json') for i,pair in enumerate(pairs) for r in pair]
        plan=dict(phase='entry',window=[1440,1500,1680,1832])
        picked=list(rules.candidates([r for p in pairs for r in p],jobs,plan))
        self.assertEqual([i for i,_ in picked],[1,3,2])
        self.assertEqual(picked[1][1]['failed_trial'],'3_-1.json')
        self.assertEqual(picked[0][1]['failed_trial'],'1_1.json')

    def test_reference_must_reproduce_observations_exactly_before_switch(self):
        tick=np.array([0,1440,1500,1564,1568])
        values=np.arange(5*700,dtype='f').reshape(5,700)
        failed=dict(t=tick,x=values)
        good=dict(t=tick,x=values.copy(),label_x=values[1:4].copy(),label_y=np.zeros((3,36),'f'))
        self.assertTrue(rules.matches_prefix(good,failed,1564,1440))
        good['x'][4,0]+=1
        self.assertTrue(rules.matches_prefix(good,failed,1564,1440))
        good['x'][3,0]+=1
        self.assertFalse(rules.matches_prefix(good,failed,1564,1440))

    def test_entry_recovery_cannot_fix_a_dose_failure_that_already_occurred(self):
        before=dict(rollout(1,1),caught_ml=20,spilled_ml=0,tipped=False,overflow_ml=0)
        after=rollout(1,-1,passed=True)
        jobs=[dict(path='positive.json'),dict(path='negative.json')]
        plan=dict(phase='entry',window=[1440,1500,1680,1832])
        self.assertEqual(list(rules.candidates([before,after],jobs,plan,require_dose=True)),[])
        before['caught_ml']=70
        self.assertEqual(len(list(rules.candidates([before,after],jobs,plan,require_dose=True))),1)

    def test_equal_weight_per_layout(self):
        result=rules.weights([2,31,64])
        self.assertAlmostEqual(sum(w.sum() for w in result),194.)
        self.assertTrue(np.allclose([w.sum() for w in result],194./3))

    def test_recovery_data_cannot_reference_another_run_or_an_unverified_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            current=root/"current"
            scene=dict(split='train',placement=[1,0,0])
            local=current/"scenes/local.json"
            write(local,dict(scene=scene,training_only=True))
            file=current/"recovery/round_000001/pair.json"
            row=dict(source=str(local),teacher="pair",scene=scene,seed=2,parent="actor",recovery_frames=1)
            write(file,row)
            with self.assertRaisesRegex(ValueError,"verified intervention prefix"):
                rules.verify_local_supervision(current,file,row,{}, {str(local)})
            other=root/"other/rounds/round_000001/00_1.json"
            write(other,dict(scene=scene,seed=2,parent="actor"))
            summary={"paired_proofs":{str(file):dict(verified_prefix=True,accepted_sha=sha(file),
                                                     frames=1,failed=str(other),failed_sha=sha(other))}}
            with self.assertRaisesRegex(ValueError,"unchanged rollout from this run"):
                rules.verify_local_supervision(current,file,row,summary,{str(local)})
            with self.assertRaisesRegex(ValueError,"this run's training catalog"):
                rules.verify_local_supervision(current,file,row,summary,set())
