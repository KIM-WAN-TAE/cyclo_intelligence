from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from k1_auto import recipes
from k1_auto.storage import write, read


class AutoFeedbackTests(unittest.TestCase):
    def test_portable_recipe_requires_independent_layouts(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            source=root/"strong"
            raw=root/"bc"
            def pair(i):
                z=dict(scene=dict(split="train",placement=[.1,i,.31,.15]),seed=i,parent="actor",
                       training_only=True,assisted=False)
                return [dict(z,sign=1,completion=True),dict(z,sign=-1,completion=False)]
            exp=dict(kind="phase",phase="entry",action="timing",model="forbidden.pt")
            fresh=dict(kind="phase",phase="entry",action="depth",counts={"entry":3})
            self.assertIsNone(recipes.publish(source,exp,pair(1)+pair(1)))
            self.assertEqual(recipes.suggest(raw,fresh,[]),fresh)
            out=recipes.publish(source,exp,pair(1)+pair(2))
            self.assertEqual(set(out),{"phase","action","procedure","training_only"})
            self.assertEqual(read(root/'feedback_recipes/entry.json'),out)
            self.assertEqual(recipes.suggest(raw,fresh,[])["action"],"timing")
            self.assertEqual(recipes.suggest(raw,dict(fresh,counts={}),[])["action"],"depth")
            self.assertEqual(recipes.suggest(raw,dict(fresh,matched_round=5),[])["action"],"depth")
            write(root/'feedback_recipes/entry.json',dict(out,model="old.pt"))
            self.assertEqual(recipes.suggest(raw,fresh,[])["action"],"depth")
            staged=dict(kind="contact",phase="entry",action="staged_seating")
            self.assertIsNone(recipes.publish(source,staged,pair(1)))
            hint=recipes.publish(source,staged,pair(1)+pair(2))
            self.assertEqual(hint["procedure"],"paired_seating_v1")
            self.assertEqual(recipes.suggest(raw,fresh,[]),fresh)
            from unittest.mock import patch
            history=[dict(kind="phase",phase="entry",action="depth")]*6
            with patch("k1_auto.policy.load",return_value=object()), patch("k1_auto.storage.sha",return_value="new"):
                trial=recipes.suggest(raw,fresh,history,raw/"actor.pt")
                self.assertEqual(trial["kind"],"contact")
                self.assertEqual(trial["action"],"staged_seating")
                self.assertEqual(recipes.suggest(raw,dict(fresh,counts={"entry":1}),history,raw/"actor.pt"),dict(fresh,counts={"entry":1}))
            mixed=pair(3)
            mixed[0]['assisted']=True
            with self.assertRaises(ValueError):recipes.publish(source,exp,mixed)
