from pathlib import Path
import tempfile
import unittest

from k1_auto.seating_feedback import COMBINED, DEPTH, paired_effect, choose, select_strategy


def pair(i, outcomes, actor):
    return [dict(training_only=True,assisted=False,full_reset=True,parent=actor,
                 scene=dict(split="train",placement=[0,i,0,0]),seed=i,source=str(i),
                 sign=sign,completion=bool(outcome))
            for sign,outcome in zip((1,-1),outcomes,strict=True)]


class ContactFeedbackTests(unittest.TestCase):
    def test_requires_matched_train_layouts(self):
        a=pair(1,[1,0],"control")
        b=pair(1,[1,1],"trial")
        self.assertEqual(paired_effect(a,b),dict(layouts=1,extra=1,better=1,worse=0))
        for overrides in [dict(seed=0),dict(assisted=True),dict(training_only=False),
                          dict(scene=dict(split="development",placement=[0,1,0,0])),
                          dict(full_reset=False),dict(sign=-1)]:
            with self.assertRaises(ValueError):paired_effect(a,[dict(b[0],**overrides),b[1]])
        with self.assertRaises(ValueError):paired_effect(a+a,b+b)
        with self.assertRaises(ValueError):paired_effect(a,b[:1])

    def test_learning_signal_requires_more_than_one_winning_layout(self):
        ref=sum((pair(i,[0,0],"control") for i in range(8)),[])
        def effect(winners):
            trials=sum((pair(i,[i in winners,i in winners],"trial") for i in range(8)),[])
            return paired_effect(ref,trials)
        self.assertEqual(choose({DEPTH:effect({0})},DEPTH),COMBINED)
        self.assertEqual(choose({DEPTH:effect({0,1})},COMBINED),DEPTH)
        self.assertEqual(choose({DEPTH:effect({0,1}),COMBINED:effect({1,2,3})},DEPTH),COMBINED)

    def test_fresh_bc_no_external_actor_or_eval(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.assertEqual(select_strategy(root,"own",[],False),(DEPTH,{}))
            previous=dict(parent="own",action="staged_seating",kind="contact",
                          experiment=dict(seat_strategy=DEPTH),changed_pairs=0)
            self.assertEqual(select_strategy(root,"own",[previous],False),(COMBINED,{}))
            self.assertEqual(select_strategy(root,"new",[previous],False),(DEPTH,{}))
            self.assertEqual(select_strategy(root,"own",[dict(previous,changed_pairs=2)],False),(DEPTH,{}))

    def test_only_complete_same_actor_pilot_can_change_procedure(self):
        from k1_auto.storage import write,sha,read
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            base=root/"interventions"
            catalog=[]
            for i in range(4):
                file=root/f"scene_{i}.json"
                write(file,dict(scene=pair(i,[1,0],"a")[0]["scene"]))
                catalog.append(str(file))
            write(root/"scenes.json",dict(training=[catalog[:2],catalog[2:]]))
            def fixture(folder,parent,tag):
                actor=folder/"prepared/model.pt"
                actor.parent.mkdir(parents=True)
                actor.write_bytes(tag.encode())
                write(actor.parent/"result.json",dict(parent=parent,sha=sha(actor),training_only=True,weight_updates=0))
                return sha(actor)
            adapter=fixture(root/"rounds/round_000095","bc","neutral")
            for name,origin in [("early_control_95",adapter),("descent_95","bc")]:
                location=base/name
                checkpoint=fixture(location,origin,name)
                train=location/"train"
                train.mkdir()
                (train/"design.npz").write_bytes(b"test basis")
                write(train/"plan.json",dict(names=catalog,parent=checkpoint,seed=0,training_only=True,
                            basis_sha=sha(train/"design.npz"),intervention=DEPTH))
                for i,scene in enumerate(catalog):
                    for row in pair(i,[i<2 and origin=="bc",False],checkpoint):
                        path=train/f"{i:02d}_{row['sign']}.json"
                        path.with_suffix(".npz").write_bytes(b"test sample")
                        write(path,dict(row,source=scene,data=sha(path.with_suffix(".npz"))))
            self.assertEqual(select_strategy(root,"bc",[],True),(COMBINED,{}))
            write(location/"comparison.json",dict(training_only=True))
            mode,evidence=select_strategy(root,"bc",[],True)
            self.assertEqual(mode,DEPTH)
            self.assertEqual(evidence[DEPTH]["extra"],2)
            self.assertEqual(select_strategy(root,"other",[],True),(COMBINED,{}))
            # Development reports have no authority over either experiment.
            write(location/"validation.json",dict(development=dict(completed=0)))
            self.assertEqual(select_strategy(root,"bc",[],True),(mode,evidence))
            (train/"00_1.npz").write_bytes(b"changed trace")
            with self.assertRaises(ValueError):
                select_strategy(root,"bc",[],True)

    def test_gate_requires_both_unassisted_reports_and_identical_policy(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from k1_auto import controller
        from k1_auto.storage import sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            initial=root/"initial.pt"
            initial.write_bytes(b"original")
            trial=root/"trial.pt"
            trial.write_bytes(b"updated")
            def result(normal,stress,n):
                return dict(count=n,normal=normal,stress=stress,completed=normal+stress,
                            checkpoint_sha256=sha(trial))
            options=SimpleNamespace(feedback=True,dev_cases=24,extended_cases=48,goal_dev=22,workers=1)
            state=dict(rounds=98,updates=98,best=str(initial),working=str(initial),
                       best_dev=result(3,3,24),best_extended=result(10,11,48))
            def check(state):
                controller.review_interventions(root,state,{"extended":[]},{"sha":"scene"},options,None)
            with patch("k1_auto.seating_feedback.ready_models",return_value=[(trial,DEPTH,dict(extra=2))]) as available, \
                 patch.object(controller,"_dev",return_value=result(11,11,24)) as dev, \
                 patch.object(controller.simulator,"evaluate",return_value=result(11,9,48)) as wide:
                check(dict(state,reference_start="late"))
                check(dict(state,working="other"))
                available.assert_not_called()
                original=dict(state)
                check(original)
                self.assertEqual(original["best"],str(initial))
                wide.return_value=dict(result(17,18,48),checkpoint_sha256="different")
                with self.assertRaises(ValueError):check(dict(state))
                wide.return_value=result(17,18,48)
                check(state)
                self.assertEqual((state["best"],state["working"],state["broad_model"]),(str(trial),)*3)
                self.assertTrue(state["dev_target_met"])
                self.assertEqual(state["best_extended"]["completed"],35)
                self.assertEqual((state["rounds"],state["updates"]),(98,98))
                self.assertEqual(dev.call_count,3)
