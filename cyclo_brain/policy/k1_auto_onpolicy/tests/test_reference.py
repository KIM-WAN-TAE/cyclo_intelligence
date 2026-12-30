"""Reference start, split integrity, and both promotion gates."""
import tempfile
import unittest
from pathlib import Path
from k1_auto import reference
from k1_auto.storage import write,sha


class ReferenceTests(unittest.TestCase):
    def test_require_same_improved_policy_on_both_splits(self):
        def result(normal,stress,digest='seed'):
            return dict(checkpoint_sha256=digest,count=24 if normal<=12 else 48,completed=normal+stress,normal=normal,stress=stress)
        def passes(normal,stress,a,b,digest='new'):
            return reference.eligible(result(normal,stress,'new'),result(a,b,digest),
                                      result(11,11),result(17,18))
        self.assertFalse(passes(11,11,17,18))
        self.assertFalse(passes(12,11,16,19))
        self.assertFalse(passes(12,11,17,18,'different'))
        self.assertTrue(passes(12,11,17,18))
        self.assertTrue(passes(11,11,18,18))

    def test_archive_recomputes_results_and_rejects_assistance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            common=dict(checkpoint_sha256='test',validation_only=True)
            jobs=[];wins=[]
            for i in range(24):
                key=f'case_{i}'
                task=dict(id=key,scene={'disturbance':{}} if i%2 else {},seed=i)
                jobs.append(task)
                trace=root/(key+'.npz')
                trace.write_bytes(b'fixture')
                if i<22:wins.append(key)
                write(root/(key+'.json'),dict(common,**task,completion=i<22,sign=0,full_reset=True,
                      assisted=False,stress=bool(i%2),split='development',trace=sha(trace)))
            write(root/'protocol.json',dict(common,scene='scene',code='actor',pull_probe_ticks=[3300,6000]))
            write(root/'report.json',dict(common,count=24,normal=11,stress=11,completed=22,
                  successful_ids=wins,protocol=sha(root/'protocol.json')))
            def verify():
                return reference.archive_report(root,'test','scene','actor',jobs,'development')
            self.assertEqual(verify()['completed'],22)
            row=root/'case_0.json'
            from k1_auto.storage import read
            write(row,dict(read(row),assisted=True))
            with self.assertRaises(ValueError):verify()
