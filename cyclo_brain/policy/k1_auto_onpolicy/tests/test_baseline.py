"""An evaluation is reused only for the identical original policy and protocol."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from k1_auto.baseline import reuse
from k1_auto.storage import read, sha, write


class BaselineReuse(unittest.TestCase):
    def test_identical_baseline_reuses_only_missing_trials(self):
        with TemporaryDirectory() as work:
            original, current=(Path(work)/n for n in ("original","current"))
            directories=[]
            for run in (original,current):
                model=run/"initial/model.pt"
                model.parent.mkdir(parents=True)
                model.write_bytes(b"identical BC")
                checkpoint=sha(model)
                write(model.parent/"result.json",dict(parent="BC",sha=checkpoint,weight_updates=0))
                write(run/"session.json",dict(bc_sha="BC"))
                directories.append(run/"evaluation"/checkpoint/"development")
            source,destination=directories
            jobs=[dict(id=f"dev_{i:02}",scene=dict(placement=[i,0,0]),seed=i) for i in range(24)]
            protocol=dict(checkpoint_sha256=checkpoint,split="development",jobs=jobs,rule="frozen")
            write(source/"protocol.json",protocol)
            write(destination/"protocol.json",dict(protocol,rule="changed"))
            with self.assertRaisesRegex(ValueError,"same complete evaluation protocol"):
                reuse(current,"original",model,destination)
            write(destination/"protocol.json",protocol)
            for job in jobs:
                file=source/(job["id"]+".npz")
                file.write_bytes(job["id"].encode())
                write(file.with_suffix(".json"),dict(job,checkpoint_sha256=checkpoint,sign=0,stress=False,
                      validation_only=True,full_reset=True,assisted=False,completion=True,trace=sha(file)))
            self.assertEqual(reuse(current,"original",model,destination),24)
            self.assertEqual(reuse(current,"original",model,destination),0)
            self.assertEqual(read(destination/"reused_baseline.json")["count"],24)
            self.assertEqual(len(list(destination.glob("*.npz"))),24)
            (source/"dev_00.npz").write_bytes(b"changed trace")
            with self.assertRaisesRegex(ValueError,"Invalid independent baseline trial"):
                reuse(current,"original",model,destination)
