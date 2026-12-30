import unittest
from k1_auto import rules, pair_evidence as evidence


def sample(i, sign=0, **values):
    row=dict(training_only=True,assisted=False,full_reset=True,scene=dict(split='train',placement=[i,0,0,0]),
             parent='actor',seed=i,source=str(i),sign=sign,parameter=[sign*.4],stress=False,
             steps=4000,opened=True,separated=True,caught_ml=72,seat=None,coupled=False,
             completion=False,early_stop='timeout',evidence=None)
    return dict(row,**values)


def branch():
    report=dict(count=24,completed=6,normal=2,stress=4,stage_progress=[24,10,6,6],checkpoint_sha256='actor')
    prior=dict(round=87,candidate='child',promoted=False,development=report,logp_verified=True,
               phase='entry',action='depth',kind='phase')
    return dict(working='child',best='leader',working_dev=report,branch_age=1,history=[prior],
                best_dev=dict(report,stage_progress=[24,9,6,6],checkpoint_sha256='leader'))


class LearningRules(unittest.TestCase):
    def test_follow_evidence_and_preserve_champion(self):
        state=branch()
        plan=dict(phase='opening',action='lift',kind='phase')
        rows=[sample(1),sample(2),sample(3),sample(4,seat=1700),sample(5,seat=1750)]
        pick=rules.follow_stage_gain(plan,state,rows,'actor')
        self.assertEqual(pick['phase'],'turn')
        self.assertEqual(pick['supported_placements'],2)
        self.assertEqual(rules.follow_stage_gain(plan,state,rows[:3],'actor')['phase'],'entry')
        self.assertIs(rules.follow_stage_gain(plan,state,[sample(1),sample(1)],'actor'),plan)
        self.assertEqual(state['best'],'leader')
        for change in (dict(branch_age=3),dict(reference_start=True),dict(working='leader'),
                       dict(working_dev=dict(state['working_dev'],normal=1,stress=5))):
            self.assertIs(rules.follow_stage_gain(plan,dict(state,**change),rows,'actor'),plan)
        self.assertEqual(rules.follow_stage_gain(dict(plan,matched_round=18),state,rows,'actor').get('matched_round'),18)
        with self.assertRaises(ValueError):
            rules.follow_stage_gain(plan,state,[sample(1),sample(2,assisted=True)],'actor')

    def test_mismatched_or_evaluation_pairs_are_rejected(self):
        a=sample(1,1,seat=1500,completion=True)
        b=sample(1,-1)
        self.assertTrue(evidence.contrast(a,b)['entry_finish'])
        for change in (dict(parent='other'),dict(sign=1),dict(seed=8),dict(parameter=[.3]),
                       dict(full_reset=False),dict(assisted=True),dict(training_only=False),
                       dict(scene=dict(placement=[1,0,0,0],split='development'))):
            with self.assertRaises(ValueError):
                evidence.contrast(a,dict(b,**change))
        self.assertFalse(evidence.contrast(a,dict(b,opened=False))['entry_response'])

    def test_condition_and_independent_support(self):
        pairs=[]
        for epoch in range(4):
            for action in ('depth','center'):
                for stress in (True,False):
                    for i in range(4):
                        win=i==0 or (i==1 and stress==(action=='depth'))
                        pairs.append(dict(placement=(epoch,i),action=action,stress=stress,batch=epoch,
                                          seat_change=win,completion_change=win,entry_response=win,entry_finish=win))
        baseline=dict(phase='entry',kind='phase',action='tilt')
        def choose(trials,stress):
            return evidence.prioritize(baseline,evidence.summarize(trials),
                                       [sample(1,stress=stress),sample(2,stress=stress)])
        self.assertEqual(choose(pairs,True)['action'],'depth')
        self.assertEqual(choose(pairs,False)['action'],'center')
        repeated=[dict(r,placement=(0,)) for r in pairs]
        self.assertIs(choose(repeated,True),baseline)
        self.assertIs(choose([r for r in pairs if r['batch']<3],True),baseline)
        self.assertIs(choose([r for r in pairs if r['action']=='depth'],False),baseline)
        self.assertIs(choose([dict(r,entry_response=False,entry_finish=False)
                              if r['batch']<2 else r for r in pairs],True),baseline)

    def test_retest_after_stall_preserves_one_exclusion_and_cooldown(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        cfg=SimpleNamespace(stagnation=3)
        rows=[sample(1),sample(2)]
        recent=[dict(kind='phase',phase='entry',action=action,parent='actor',promoted=False)
                for action in ['tilt','depth','center']]
        history=dict(history=recent,working='winner',best='winner')
        exp=dict(phase='entry',action='tilt',kind='phase',excluded=['depth','center'])
        trials=[dict(action=action,batch=n,placement=(n,i),stress=False,seat_change=True,
                     completion_change=True,entry_response=i<score,entry_finish=i<score)
                for n in range(4) for i in range(4)
                for action,score in [('depth',2),('center',4),('tilt',1)]]
        with patch.object(evidence,'collect',return_value=trials) as collect:
            pick=evidence.suggest(None,history,None,exp,rows,'actor',cfg)
            self.assertEqual(pick['action'],'depth')
            self.assertEqual(pick['excluded'],['center'])
            self.assertEqual(exp['excluded'],['depth','center'])
            recent[-1]['experiment']=pick
            self.assertIs(evidence.suggest(None,history,None,exp,rows,'actor',cfg),exp)
            self.assertEqual(collect.call_count,1)
