"""Run in run.sh's Python environment for policy and sensor integration tests."""
import importlib.util
import unittest
import tempfile
from pathlib import Path

import numpy as np

if importlib.util.find_spec("torch") and importlib.util.find_spec("policy"):
    import torch
    from policy.direct_bc.contact_features import ContactFeatures
    from k1_auto import contact_search as contact
else:
    contact=None


@unittest.skipIf(contact is None, "Requires the project's robot runtime")
class ContactTests(unittest.TestCase):
    def test_plateau_uses_distinct_actions_on_own_training_parent(self):
        row=dict(kind="phase",phase="entry",parent="bc",changed_pairs=2,action="center")
        h=[row,dict(row,action="depth")]
        self.assertTrue(contact.staged_plateau(h,"bc",3,8))
        self.assertFalse(contact.staged_plateau([row,row],"bc",3,8))
        self.assertFalse(contact.staged_plateau(h,"ref",3,8))
        self.assertFalse(contact.staged_plateau(h,"bc",2,8))
        self.assertFalse(contact.staged_plateau(h+[dict(row,kind="contact")],"bc",3,8))
        self.assertFalse(contact.staged_plateau(h+[dict(row,promoted=True)],"bc",3,8))

    def test_approach_replay_uses_only_past_sensor_frames_and_resets(self):
        from k1_auto import approach
        from types import SimpleNamespace
        def forecast(frames):
            return frames[:, -1, :2]
        actor=SimpleNamespace(focus_inputs=SimpleNamespace(forecast_fit=True,forecast=forecast))
        clock=np.r_[np.arange(1504,1584,8), np.arange(1512,1580,4)]
        x=np.zeros((len(clock),700),dtype="f")
        x[:,0]=clock
        x[10:,1]=1
        y=approach.replay(actor,x,clock)
        np.testing.assert_array_equal(y[clock<1556,700:],0.)
        np.testing.assert_array_equal(y[7:10,700:],np.tile([1552,0],(3,1)))
        np.testing.assert_array_equal(y[-3:,700:],np.tile([1556,1],(3,1)))
        np.testing.assert_array_equal(approach.replay(actor,y,clock),y)
        np.testing.assert_array_equal(approach.replay(object(),y,clock),x)

    def test_training_comparison_is_paired_and_unassisted(self):
        def make(sign,success):
            return dict(source="a", seed=1, sign=sign, parent="actor", training_only=True,
                        assisted=False, scene={"split":"train"}, seat=1800 if success else None,
                        completion=success)
        a,b=make(1,True),make(-1,False)
        reference=contact.pair_report([a,b])
        self.assertEqual(reference["totals"]["informative"],1)
        self.assertEqual(reference["totals"]["early_completions"],0)
        early=contact.pair_report([dict(a,seat=1799),dict(b,seat=1800)],reference)
        self.assertEqual(early["totals"]["extra_early_seats"],1)
        self.assertEqual(early["totals"]["early_completions"],1)
        contrast=contact.pair_report([a,make(-1,True)],reference)
        self.assertEqual(contrast["totals"]["extra_completions"],1)
        seated=contact.pair_report([a,dict(b,seat=1973)],reference)
        self.assertEqual(seated["totals"]["extra_seats"],1)
        self.assertEqual(seated["totals"]["extra_completions"],0)
        with self.assertRaises(ValueError):
            contact.pair_report([a,dict(b,assisted=True)])
        with self.assertRaises(ValueError):
            contact.pair_report([a,dict(b,scene={"split":"development"})])
        with self.assertRaises(ValueError):
            contact.pair_report([a,dict(b,seed=2)])

    def test_unsupported_fits_are_rejected(self):
        with self.assertRaises(contact.Unavailable):
            contact.geometry(np.zeros((10,10,5)),np.zeros(10,dtype=bool))

    def test_feedback_pair_and_control_use_same_parent(self):
        from k1_auto.storage import sha
        from k1_auto.settings import BC
        from k1_auto.policy import load
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/"actor.pt"
            model=load(BC)
            torch.save({"model":model.state_dict()},parent)
            history=[dict(kind="phase",phase="entry",action="tilt",
                          promoted=False,parent=sha(parent),round=i) for i in range(1,7)]
            setting=dict(kind="phase",phase="entry",action="depth",counts=dict(entry=2))
            probes=[dict(opened=True,separated=True,seat=None,steps=3300)]*2
            a=contact.select(Path(tmp),parent,probes,history,setting,7)
            self.assertEqual(a["kind"],"contact")
            history.append(dict(a,parent=sha(parent),round=7,promoted=False))
            b=contact.select(Path(tmp),parent,probes,history,setting,8)
            self.assertEqual(b["action"],"timing")
            self.assertEqual(b["matched_round"],7)
            from k1_auto import rules
            self.assertEqual(rules.window(b,8),rules.APPROACH)
            self.assertEqual(rules.window(dict(b,matched_round=None),8),rules.WINDOWS["entry"])
            side=dict(kind="phase",phase="opening",action="grip",parent="child",round=8,promoted=False)
            self.assertEqual(contact.select(Path(tmp),parent,probes,history+[side],setting,9)["matched_round"],7)
            paired=dict(b,experiment=b,parent=sha(parent),round=9,promoted=False)
            self.assertNotIn("matched_round",contact.select(Path(tmp),parent,probes,history+[side,paired],setting,10))
            # Even one seat does not justify repeating an unsuccessful XY fit.
            trial=dict(history[-1],action="approach_forecast",
                       train_comparison=dict(totals=dict(layouts=5,seats=1,wins=0)))
            history2=history[:-1]+[trial,side,paired]
            self.assertNotIn("calibration_reference",contact.select(Path(tmp),parent,probes,history2,setting,10))
            retry=dict(history[0],round=10)
            choice=contact.select(Path(tmp),parent,probes,history2+[retry],setting,11)
            self.assertEqual(choice["action"],"approach_depth")
            self.assertEqual(choice["calibration_reference"],7)
            self.assertNotIn("calibration_reference",contact.select(
                Path(tmp),parent,probes,history[:-1]+[dict(trial,parent="other"),side,paired,retry],setting,11))
            history[-1]["parent"]="different"
            self.assertNotIn("matched_round",contact.select(Path(tmp),parent,probes,history,setting,8))

    def test_no_observer_on_healthy_or_ineligible_batch(self):
        recipe=dict(kind="phase",phase="entry",action="tilt",counts={"entry":3})
        self.assertEqual(contact.select(Path("."),Path("missing.pt"),[],[],recipe,1),recipe)
        history=[dict(promoted=True)]*7
        self.assertEqual(contact.select(Path("."),Path("missing.pt"),[],history,recipe,8),recipe)

    def test_sensor_design_uses_only_held_out_causal_inputs(self):
        class Features:
            indices=torch.arange(5)
            def estimate(self,x):
                return torch.zeros(*x.shape[:-1],6)
        class Parent:
            focus_inputs=Features()
        rng=np.random.default_rng(7)
        examples=[]
        for i in range(80):
            x=np.zeros((10,700),dtype="f")
            x[:,:5]=rng.normal(size=(10,5))
            pose=np.zeros((10,6))
            pose[:,:3]=x[:,:3]
            pose[:,3:5]=x[:,3:5]*4
            examples.append((i,x,pose,i%3==0))
        fit,axes,stats=contact.sensors(Parent(),examples)
        self.assertEqual(fit.shape,(10,5,12))
        np.testing.assert_allclose(axes@axes.T,np.eye(3),atol=1e-6)
        self.assertGreater(min(stats["heldout_r2"]),.9)
        self.assertTrue(torch.isfinite(fit).all())

    def test_signed_gate_installation_is_neutral(self):
        from k1_auto.settings import BC, WINDOWS
        from k1_auto.policy import load
        m=load(BC)
        m.enable_touch_history(15)
        n=len(WINDOWS)
        state=dict(indices=torch.arange(3),ticks=torch.tensor([1500.,1660.]),
                coef=torch.zeros(12,3), center=torch.zeros(12,3),
                scales=torch.full((2,2),160.),envelopes=torch.tensor(list(WINDOWS.values())).float(),
                weight=torch.zeros(384,n*7))
        state["weight"][0,n+6*4]=.01
        state["weight"][1,1]=.02
        m.focus_inputs=ContactFeatures(state)
        m.focus_inputs.load_state_dict(state)
        x=torch.zeros(128,700)
        x[:,522]=torch.linspace(0.,1.,128)
        fit=torch.zeros(10,5,10)
        fit[:,0,-1]=torch.tensor(contact.KNOTS)
        fit[:,1,:-1]=1.
        fit[:,2:,-1]=1.
        with torch.no_grad():
            before=m.targets(x)
            contact.install(m,fit,x)
            torch.testing.assert_close(m.targets(x),before,atol=2e-7,rtol=0)
            m.focus_inputs.weight[0,-1]=.02
            x[:,522]=torch.tensor([1570.,1584.,1636.,1700.]*32)/2780.
            values=m.focus_inputs.encode(x)[:,-1]
            self.assertTrue(torch.all(values[1::4]>.99))
            self.assertEqual(values.view(-1,4)[:,[0,2,3]].count_nonzero().item(),0)
