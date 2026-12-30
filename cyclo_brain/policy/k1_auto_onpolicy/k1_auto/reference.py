"""Explicit, isolated reference-actor warm start for the same on-policy controller."""
from pathlib import Path
import shutil

from .settings import SINGLE
from .storage import read,write,sha

REFERENCE_SHA="f78b0b78d40a4b51ab06a8f563c4f73cb916d6ae69f6cc8fdbfcecb41e352c9e"
SEED_PARENT="687179d33bf58f136a70ce8b9d9adb8f7bec9cf9015a44aa8bb380cca7b1e9c2"


def checkpoint():
    return SINGLE/"focus_20261223/goal90_v1/opening_timing"/SEED_PARENT/"candidate_dapg/model.pt"


def archive_report(folder, actor_sha, scene_sha, signature, jobs, split):
    """Verify every historical trace and recompute the aggregate. Never return per-scene labels."""
    from .rules import stage_progress
    report=read(folder/"report.json")
    protocol=read(folder/"protocol.json")
    if (sha(folder/"protocol.json")!=report["protocol"] or protocol["scene"]!=scene_sha
            or protocol["code"]!=signature or protocol["checkpoint_sha256"]!=actor_sha
            or report["checkpoint_sha256"]!=actor_sha or not report["validation_only"]
            or protocol["pull_probe_ticks"]!=[3300,6000] or not protocol["validation_only"]):
        raise ValueError("Incompatible reference protocol")
    expected={"development":24,"extended":48}[split]
    if len(jobs)!=expected or len({j["id"] for j in jobs})!=expected:
        raise ValueError("Incomplete reference manifest")
    rows=[]
    for job in jobs:
        file=folder/(job["id"]+".json")
        row=read(file)
        if (row["id"]!=job["id"] or row["scene"]!=job["scene"] or row["seed"]!=job["seed"]
                or row["checkpoint_sha256"]!=actor_sha or row["split"]!="development"
                or row["stress"]!=("disturbance" in job["scene"]) or not row["full_reset"]
                or row["assisted"] or not row["validation_only"] or row["sign"]!=0
                or row["trace"]!=sha(file.with_suffix(".npz"))):
            raise ValueError(f"Invalid unassisted reference trial {file}")
        rows.append(row)
    totals=dict(count=len(rows),completed=sum(x["completion"] for x in rows),
                normal=sum(x["completion"] and not x["stress"] for x in rows),
                stress=sum(x["completion"] and x["stress"] for x in rows))
    if any(report[k]!=v for k,v in totals.items()) or sorted(report["successful_ids"])!=sorted(
            x["id"] for x in rows if x["completion"]):
        raise ValueError("Reference summary does not match its signed traces")
    return dict(totals,checkpoint_sha256=actor_sha,split=split,validation_only=True,
                protocol=report["protocol"],archive=str(folder/"report.json"),archive_sha=sha(folder/"report.json"),
                stage_progress=list(stage_progress(rows)),successful_ids=sorted(report["successful_ids"]))


def bootstrap(root,cfg,manifest):
    from . import policy,simulator
    source=checkpoint()
    metadata=read(source.parent/"result.json")
    if (sha(source)!=REFERENCE_SHA or metadata["scene"]!=cfg["sha"] or metadata["parent"]!=SEED_PARENT
            or not metadata["training_only"] or not metadata["logp_verified"]):
        raise ValueError("Unverified timing reference")
    base=SINGLE/"focus_20261223/goal90_v2"
    reports={}
    for split,folder in (("development",base/"evaluation"/REFERENCE_SHA/"development"),
                         ("extended",base/"extended_development"/REFERENCE_SHA)):
        if read(folder/"protocol.json")["rule"]!=simulator.evaluation.minute.RULE:
            raise ValueError("Reference physical rule changed")
        reports[split]=archive_report(folder,REFERENCE_SHA,cfg["sha"],simulator.evaluation.protocol_signature(),
                                      manifest[split],split)
    folder=root/"reference"
    folder.mkdir(exist_ok=True)
    model=folder/"model.pt"
    if not model.exists():
        temp=model.with_suffix(".tmp")
        shutil.copyfile(source,temp)
        if sha(temp)!=REFERENCE_SHA:raise ValueError("Reference copy mismatch")
        temp.replace(model)
    if sha(model)!=REFERENCE_SHA:raise ValueError("Reference actor mismatch")
    policy.load(model)
    write(folder/"result.json",dict(metadata,sha=REFERENCE_SHA,imported_from=str(source),
          algorithm="reference_22_warm_start",training_only=True,weight_updates=0),immutable=True)
    write(folder/"baseline.json",reports,immutable=True)
    return model,reports


def eligible(dev,extended,baseline,wide):
    """Keep the same checkpoint across both gates and require an actual gain."""
    return (dev["count"]==24 and extended["count"]==48
            and dev["checkpoint_sha256"]==extended["checkpoint_sha256"]
            and dev["completed"]>=max(22,baseline["completed"])
            and dev["normal"]>=baseline["normal"] and dev["stress"]>=baseline["stress"]
            and extended["completed"]>=wide["completed"]
            and extended["normal"]>=wide["normal"] and extended["stress"]>=wide["stress"]
            and (dev["completed"]>baseline["completed"] or extended["completed"]>wide["completed"]))
