import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from k1_auto import rules, scenes
from k1_auto.settings import SINGLE
from k1_auto.storage import write, read


def row(**overrides):
    item = dict(completion=False, opened=True, separated=True, steps=6000, caught_ml=72,
                spilled_ml=0., seat=None, coupled=False, early_stop="timeout", evidence=None)
    item.update(overrides)
    return item


class RuleTests(unittest.TestCase):
    def test_training_entry_depth_only_breaks_unresolved_pairs(self):
        trial=row(training_only=True,assisted=False,scene={"split":"train"},failure="entry",
                  tipped=False,overflow_ml=0.)
        motion=np.array([[1599,0,0,100],[1600,0,0,2],[1630,0,0,2],[1699,0,0,2],[1700,0,0,100]],float)
        near=rules.approach_credit(trial,motion)
        self.assertAlmostEqual(near,np.exp(-2/3))
        motion[:,3]+=3
        far=rules.approach_credit(trial,motion)
        self.assertGreater(rules.approach_contrast([near,far]),0.)
        self.assertEqual(rules.approach_contrast([far,near]),-rules.approach_contrast([near,far]))
        for override in (dict(seat=1660),dict(completion=True),dict(caught_ml=45),
                         dict(spilled_ml=11),dict(tipped=True),dict(overflow_ml=1)):
            self.assertEqual(rules.approach_contrast([near,rules.approach_credit(dict(trial,**override),motion)]),0.)
        self.assertIsNone(rules.approach_credit(trial,motion[:1]))
        for override in (dict(assisted=True),dict(training_only=False),dict(scene={"split":"development"})):
            with self.assertRaises(ValueError):
                rules.approach_credit(dict(trial,**override),motion)

    def test_first_failure(self):
        self.assertEqual(rules.failure(row(early_stop="detector")), "perception")
        self.assertEqual(rules.failure(row(opened=False)), "opening")
        self.assertEqual(rules.failure(row(early_stop="spill",steps=1200)), "pour")
        self.assertEqual(rules.failure(row()), "entry")
        self.assertEqual(rules.failure(row(seat=1640)), "turn")
        self.assertEqual(rules.failure(row(seat=1640,evidence={"released_ticks":50})), "seal")
        self.assertEqual(rules.failure(row(completion=True)), "success")

    def test_phase_selection_uses_current_probes(self):
        probes = [row(axis_scores={"center":1,"depth":2,"tilt":4}) for _ in range(4)]
        result = rules.choose_experiment(probes, [], 1)
        self.assertEqual(result["phase"],"entry")
        self.assertEqual(result["action"],"tilt")
        self.assertEqual(rules.choose_experiment(probes, [], 4)["kind"],"global")

    def test_feedback_replays_plateau(self):
        from k1_auto.settings import Config
        cfg=Config(feedback=True,warmup_min=3,warmup_max=6,stagnation=3)
        history=[dict(kind="action_dapg", phase="entry", action="center",
                      promoted=i==3, changed_pairs=1, stage_gain=True) for i in range(1,7)]
        self.assertTrue(rules.use_warmup(history[:3],4,cfg,False))
        self.assertFalse(rules.use_warmup(history,7,cfg,False))
        self.assertFalse(rules.use_warmup(history[:3],4,cfg,True))
        probes=[row(axis_scores=dict(center=3.,depth=2.,tilt=1.))]
        for expected in ("center","depth","timing"):
            recipe=rules.choose_experiment(probes,history,len(history)+1,feedback=True)
            self.assertEqual(recipe["kind"],"phase")
            self.assertEqual(recipe["action"],expected)
            history.append(dict(recipe, promoted=False,changed_pairs=0))
        self.assertFalse(rules.use_warmup(history,10,cfg,False))

    def test_exploration_confidence(self):
        self.assertEqual(rules.pair_confidence([[1,0]]*8,4),(8,1.))
        self.assertEqual(rules.pair_confidence([[1,0]]*8,0),(8,.75))
        self.assertEqual(rules.pair_confidence([[2,0],[-1,0]],1),(1,.5))

    def test_champion_versus_working_branch(self):
        parent=dict(count=24,completed=15,normal=7,stress=8,successful_ids=["a"],
                    stage_progress=[24,17,15,15])
        grip=dict(count=24,completed=14,normal=8,stress=6,successful_ids=["b"],
                  stage_progress=[24,19,14,14])
        self.assertFalse(rules.promote(parent,grip))
        self.assertTrue(rules.keep_branch(parent,grip))
        self.assertEqual(rules.changes(parent,grip),{"gained":["b"],"lost":["a"],"net":0})

    def test_initial_bc_can_accumulate_updates(self):
        bc=dict(completed=0,stage_progress=[12,1,0,0])
        tie=dict(completed=0,stage_progress=[12,1,0,0])
        self.assertTrue(rules.continue_warmup(bc,bc,tie))
        self.assertFalse(rules.continue_warmup(bc,bc,dict(completed=0,stage_progress=[8,0,0,0])))

    def test_discovery_keeps_valid_time_window(self):
        for phase in rules.WINDOWS:
            for index in range(4):
                a,b,c,d=rules.window(dict(phase=phase,action="discover",kind="phase"),index)
                self.assertTrue(0<=a<b<c<d<=2780)

    def test_curriculum_has_distinct_balanced_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            catalog=[]
            for idx in range(16):
                paths=[]
                for stress in (0,1):
                    sc=dict(placement=[idx,0,0,0],split="train",hand="left")
                    if stress:sc["disturbance"]={}
                    p=base/f"{idx}_{stress}.json"
                    write(p,{"scene":sc})
                    paths.append(str(p))
                catalog.append(paths)
            probes=[dict(source=catalog[0][0],failure="entry"),
                    dict(source=catalog[1][1],failure="entry")]
            selected=scenes.choose({"training":catalog},probes,"entry",8,22)
            scs=[read(p)["scene"] for p in selected]
            self.assertEqual(len({tuple(s["placement"]) for s in scs}),8)
            self.assertEqual(sum("disturbance" in s for s in scs),4)
            self.assertIn(catalog[0][0],selected)
            self.assertIn(catalog[1][1],selected)

    def test_historical_scale_replay(self):
        files=sorted((SINGLE/"focus_20261223").glob("joint_loop_*/chosen.json"))
        if not files:
            self.skipTest("Archived training decisions are available with the historical replay inputs")
        records=[]
        for path in files:
            d=json.loads(path.read_text())
            if "aligned" not in d:continue
            expected=1 if d["aligned"]<8 else 3 if d["changed"]>=2 else 2
            records.append((expected,int(d["source"].split("_")[-1])))
        self.assertGreaterEqual(len(records),28)
        self.assertTrue(all(a==b for a,b in records))


if __name__=="__main__":
    unittest.main()
