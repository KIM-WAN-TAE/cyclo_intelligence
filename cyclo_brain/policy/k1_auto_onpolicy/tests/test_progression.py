from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np

from k1_auto import axis_training, learner, policy, progression
from k1_auto.settings import Config
from k1_auto.storage import npz


def row(i,parent,stage,stress=False):
    data=dict(split="train",placement=[i,0,0])
    if stress:
        data["disturbance"]={}
    return dict(source=str(i),seed=i,scene=data,stress=stress,parent=parent,sign=0,
                training_only=True,assisted=False,full_reset=True,opened=stage>=1,
                separated=stage>=1,caught_ml=70 if stage>=2 else 15,spilled_ml=0,
                overflow_ml=0,tipped=False,seat=1600 if stage>=3 else None,
                coupled=stage>=4,completion=stage>=5,steps=6000)


class RuleBasedWorkflow(unittest.TestCase):
    def test_focused_plan_sets_smaller_parameter_kl(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            parent=root/"model.pt"
            parent.write_bytes(b"checkpoint")
            for mode,limit in ((True,.015),(False,.06)):
                folder=root/str(mode)
                config=Config(feedback=mode,rule_based=mode)
                with patch.object(learner,"basis",return_value=("focus_inputs.weight",np.zeros((2,1,1)),[])), \
                     patch.object(learner,"recovery_direction",return_value=(None,[])):
                    plan=learner.phase_plan(root,parent,[],"entry","center",(1440,1500,1680,1832),
                                            18,folder,3,[],[],config,"phase")
                self.assertEqual(plan["max_kl"],limit)

    def test_live_schedule_freezes_eight_round_transition_without_changing_the_session(self):
        old=Config(feedback=True,rule_based=True,warmup_min=110,warmup_max=110)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(axis_training.for_schedule(root,old,"8").warmup_max,8)
            self.assertEqual(axis_training.read(root/"warmup_schedule.json"),{"action_rounds":8,"focused_from":9})
            self.assertEqual(axis_training.for_schedule(root,old,None).warmup_max,8)
            self.assertEqual(old.warmup_max,110)
            with self.assertRaisesRegex(ValueError,"already frozen"):
                axis_training.for_schedule(root,old,"110")

    def test_historical_exploration_with_fresh_scene_pairs(self):
        for i in range(1,9):
            ar=dict(table=[{"sigma":[1]*4} for _ in range(6)])
            starts=axis_training.exploration(i,6,ar)
            self.assertEqual(starts.count(875),2)
            self.assertEqual(starts.count(1410),4)
            self.assertTrue(all(x==y for x,y in zip(starts[::2],starts[1::2])))
        self.assertEqual(axis_training.exploration(9,6,ar),[875]*6)
        self.assertEqual(ar["table"][1]["sigma"][:2],[.25,.18])

    def test_matched_progress_and_stratum_regression(self):
        old=[row(0,"before",2),row(1,"before",2,True),row(2,"before",5,True)]
        stage=[row(0,"after",3),row(1,"after",3,True),row(2,"after",5,True)]
        result=progression.matched_outcome(old,stage,"before","after")
        self.assertEqual(result["decision"],"stage")
        more=[row(0,"after",5),row(1,"after",5,True),row(2,"after",4,True)]
        self.assertEqual(progression.matched_outcome(old,more,"before","after")["decision"],"completion")
        more[1]=row(1,"after",4,True)
        self.assertEqual(progression.matched_outcome(old,more,"before","after")["decision"],"regression")
        with self.assertRaises(ValueError):
            progression.matched_outcome(old,[dict(stage[0],assisted=True),*stage[1:]],"before","after")
        with self.assertRaises(ValueError):
            progression.matched_outcome([old[0]]*2,[stage[0]]*2,"before","after")

    def test_provisional_stop_and_revert_to_verified_anchor(self):
        s={"best":"champion"}
        neutral={"decision":"neutral"}
        for i in range(2):
            result,path,branch=progression.advance(s,"child",neutral)
            self.assertEqual(result,"provisional")
            s["rule_branch"]=branch
        self.assertEqual(progression.advance(s,"unmeasured",neutral)[:2],("rollback","champion"))
        self.assertEqual(progression.advance(s,"warmup",neutral,action_warmup=True)[:2],("evaluate","warmup"))
        result,path,branch=progression.advance(s,"child",{"decision":"stage"})
        self.assertEqual(result,"advance")
        self.assertEqual(branch["anchor"],"child")
        self.assertEqual(s["best"],"champion")

    def test_warmup_checks_the_accumulated_candidate_against_its_block_parent(self):
        s=dict(best="original",best_dev={})
        cfg=SimpleNamespace(warmup_max=110)
        with patch.object(progression,"WARMUP_CHECK_INTERVAL",3), \
             patch.object(progression,"compare",return_value={"decision":"regression"}) as compare, \
             patch.object(progression,"sha",side_effect=lambda x:str(x)):
            parent=Path("original")
            for i in (1,2,3):
                record=dict(kind="action_dapg",round=i)
                candidate=Path(f"candidate_{i}")
                approved,working,_=progression.review(
                    Path("."),Path("."),{},s,record,parent,candidate,1,cfg,None,None)
                self.assertFalse(approved)
                if i<3:
                    self.assertEqual(working,str(candidate))
                    self.assertEqual(record["rule_decision"],"warmup_accumulate")
                    compare.assert_not_called()
                parent=candidate
            self.assertEqual(working,"original")
            self.assertEqual(record["check_parent"],"original")
            self.assertNotIn("warmup_check",s)
            self.assertEqual(compare.call_args.args[3:5],(Path("original"),Path("candidate_3")))

    def test_warmup_diagnoses_from_recent_signed_outcomes(self):
        self.assertEqual(progression.rules.choose_action_warmup([])["phase"],"entry")
        result=progression.rules.choose_action_warmup(
            [{"failure":phase} for phase in ("entry","opening","opening","success")])
        self.assertEqual((result["kind"],result["phase"]),("action_dapg","opening"))

    def test_historical_focus_corrects_pouring_before_trying_entry(self):
        a=dict(row(0,"parent",1),steps=2800)
        b=dict(row(1,"parent",1,True),steps=2800)
        guess=dict(kind="phase",phase="entry",action="center")
        result=progression.historical_focus(guess,[a,b],[])
        self.assertEqual((result["phase"],result["action"]),("pour","pitch"))
        result=progression.historical_focus(guess,[dict(a,caught_ml=68),dict(b,caught_ml=69)],[])
        self.assertEqual((result["phase"],result["action"]),("entry","center"))

    def test_focused_fallback_remains_local_when_dose_is_invalid(self):
        old_phase=dict(kind="phase",phase="entry",action="depth",promoted=False,changed_pairs=1)
        probe=dict(row(0,"parent",1),steps=2700,caught_ml=15)
        selection=progression.rules.choose_experiment(
            [probe],[old_phase]*4,9,feedback=True,focused=True)
        self.assertEqual((selection["kind"],selection["phase"]),("phase","pour"))

    def test_late_spill_does_not_hide_the_failed_contact_stage(self):
        receipt=dict(row(0,"parent",2),steps=3622,early_stop="overflow",overflow_ml=.4,
                     dose_at_entry=dict(caught_ml=79,spilled_ml=0,tipped=False,overflow_ml=0))
        self.assertEqual(progression.rules.focused_failure(receipt),"entry")
        receipt["dose_at_entry"]["caught_ml"]=89
        self.assertEqual(progression.rules.focused_failure(receipt),"pour")

    def test_exhausted_focused_directions_do_not_repeat_the_excluded_action(self):
        probe=dict(row(0,"parent",1),steps=2500)
        history=[dict(kind="phase",phase="pour",action=a,promoted=False,changed_pairs=1)
                 for a in ("pitch","height")]
        result=progression.rules.choose_experiment([probe],history,13,feedback=True,focused=True)
        self.assertEqual((result["kind"],result["phase"],result["action"]),("phase","pour","discover"))
        self.assertNotIn(result["action"],result["excluded"])

    def test_no_geometry_fit_when_no_probe_reaches_action_window(self):
        with TemporaryDirectory() as tmp:
            probe=Path(tmp)/"probe.json"
            active=(1440,1500,1680,1832)
            npz(probe.with_suffix(".npz"),t=[0,4,8,1440])
            self.assertFalse(policy.phase_observed([probe],active))
            npz(probe.with_suffix(".npz"),t=[0,4,8,1452])
            self.assertTrue(policy.phase_observed([probe],active))

    def test_gain_in_small_set_does_not_override_wider_subgroup_loss(self):
        incumbent=dict(count=24,completed=21,normal=11,stress=10,successful_ids=[])
        challenger=dict(count=24,completed=22,normal=11,stress=11,successful_ids=[],checkpoint_sha256="next")
        wide_before=dict(count=48,completed=36,normal=18,stress=18,checkpoint_sha256="best")
        wide_after=dict(count=48,completed=37,normal=20,stress=17,checkpoint_sha256="next")
        s=dict(best="best",best_dev=incumbent,best_extended=wide_before)
        cfg=SimpleNamespace(workers=1,goal_dev=22)
        record={}
        with patch.object(progression,"compare",return_value={"decision":"completion"}), \
             patch.object(progression,"sha",side_effect=lambda x:str(x)), \
             patch.object(progression.simulator,"evaluate",return_value=wide_after), \
             patch.object(progression.rules,"changes",return_value={}):
            approved,next_model,_=progression.review(
                Path("."),Path("."),{"extended":[]},s,record,Path("best"),Path("next"),
                1,cfg,None,lambda *args:challenger)
        self.assertFalse(approved)
        self.assertEqual(next_model,"best")
        self.assertTrue(record["extended_rollback"])
        self.assertEqual(s["best_extended"],wide_before)
        self.assertEqual(s["rule_target"],dict(model="next",development=challenger,extended=wide_after))
