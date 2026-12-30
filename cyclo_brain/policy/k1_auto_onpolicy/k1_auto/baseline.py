"""Reuse only an interchangeable, independently measured original-BC baseline."""
from pathlib import Path
from shutil import copyfile

from .storage import read, sha, write


def reuse(root, source_name, actor, directory):
    if not source_name or Path(source_name).name!=source_name or source_name in (".","..",root.name):
        raise ValueError("Choose a separate baseline run directory")
    original=root.parent/source_name
    checkpoint=sha(actor)
    parent=read(root/"session.json")["bc_sha"]
    for run in (root,original):
        initial=run/"initial/model.pt"
        proof=read(initial.parent/"result.json")
        if (read(run/"session.json")["bc_sha"]!=parent or proof["parent"]!=parent
                or proof["weight_updates"]!=0 or proof["sha"]!=checkpoint or sha(initial)!=checkpoint):
            raise ValueError("Baseline reuse requires identical original BC checkpoints")

    source=original/"evaluation"/checkpoint/"development"
    protocol_path=directory/"protocol.json"
    protocol=read(protocol_path)
    jobs=protocol["jobs"]
    if (protocol["checkpoint_sha256"]!=checkpoint or protocol["split"]!="development"
            or len(jobs)!=24 or len({job["id"] for job in jobs})!=24
            or sha(source/"protocol.json")!=sha(protocol_path)):
        raise ValueError("Baseline reuse requires the same complete evaluation protocol")

    trials=[]
    for job in jobs:
        receipt=source/(job["id"]+".json")
        result=read(receipt)
        trace=receipt.with_suffix(".npz")
        location=directory/receipt.name
        if (any(result[k]!=job[k] for k in ("id","scene","seed"))
                or result["checkpoint_sha256"]!=checkpoint or result["sign"]!=0
                or result["stress"]!=("disturbance" in job["scene"]) or type(result["completion"]) is not bool
                or not result["validation_only"] or not result["full_reset"] or result["assisted"]
                or result["trace"]!=sha(trace)):
            raise ValueError(f"Invalid independent baseline trial: {receipt}")
        if location.exists():
            if read(location)!=result or result["trace"]!=sha(location.with_suffix(".npz")):
                raise ValueError(f"Existing baseline trial disagrees with source: {location}")
        else:
            trials.append((trace,location,result))
    for trace,location,result in trials:
        copyfile(trace,location.with_suffix(".npz"))
        write(location,result,immutable=True)
    proof=dict(source_run=source_name,checkpoint_sha256=checkpoint,protocol=sha(protocol_path),
               count=len(jobs),validation_only=True)
    write(directory/"reused_baseline.json",proof,immutable=True)
    return len(trials)
