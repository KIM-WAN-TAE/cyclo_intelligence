"""Summarize the evidence produced by a real run, including cache integrity."""
from pathlib import Path

from .storage import read, sha, write


def verification(root,state):
    session=read(root/"session.json")
    initial=read(root/"initial/result.json")
    assert initial["parent"]==session["bc_sha"]
    assert initial["sha"]==sha(root/"initial/model.pt")
    demos=read(root/"demonstrations.json")
    assert len(demos["sources"])==48 and demos["sha"]==sha(root/"demonstrations.npz")
    recoveries=[];rollouts=0;probes=0;updates=[]
    for record in state["history"]:
        directory=root/"rounds"/f"round_{record['round']:06d}"
        probes+=len(list((directory/"probe").glob("[0-9]*.json")))
        files=list((directory/"train").glob("[0-9]*.json"))
        for file in files:
            row=read(file)
            if row.get("invalid_behavior"):
                assert row["early_stop"]=="detector" and not row["success"]
                continue
            digest=row.get("data",row.get("trajectory_sha256"))
            assert digest==sha(file.with_suffix(".npz"))
        rollouts+=len(files)
        if record.get("candidate"):
            candidate=Path(record["candidate"])
            meta=read(candidate.parent/"result.json")
            assert meta["sha"]==sha(candidate)
            checked=record.get("training_check")
            report=record.get("development")
            if checked:
                assert checked==read(directory/"training_check/report.json")
                assert checked["candidate"]==meta["sha"] and checked["parent"]==record.get("check_parent",record["parent"])
                assert checked["training_only"]
            if report:
                assert report["checkpoint_sha256"]==meta["sha"]
            else:
                deferred=(session["config"].get("rule_based") and record["kind"]=="action_dapg"
                          and record.get("rule_decision")=="warmup_accumulate" and meta["logp_verified"])
                assert (checked or deferred) and not record["promoted"]
            updates.append(dict(round=record["round"],algorithm=meta["algorithm"],candidate=str(candidate),
                                logp_verified=meta["logp_verified"],kl=meta.get("kl"),
                                completion=report and report["completed"],count=report and report["count"],
                                training_check=checked and checked["decision"],promoted=record["promoted"]))
        for name in record["recovery"]:
            file=Path(name);row=read(file)
            assert row["data"]==sha(file.with_suffix(".npz")) and row["completion"] and row["assisted"]
            recoveries.append(dict(file=name,frames=row["recovery_frames"],caught_ml=row["caught_ml"],
                                   seat=row["seat"],coupled=row["coupled"]))
    result=dict(initial_bc=session["initial_bc"],initial_bc_sha=session["bc_sha"],
                baseline=state["baseline_dev"],best=state["best_dev"],completed_rounds=state["rounds"],
                actual_probes=probes,actual_exploration_rollouts=rollouts,actual_weight_updates=updates,
                verified_recoveries=recoveries,development_target_met=state["dev_target_met"],
                final_target_met=state["target_met"],diagnostic=state["best_dev"]["count"]!=24)
    if state.get("reference_start"):
        actor=root/"reference/model.pt"
        assert sha(actor)==state["reference_start"]==state["baseline_dev"]["checkpoint_sha256"]
        result.update(starting_actor=str(actor),reference_sha=sha(actor),origin="reference_22")
    write(root/"verification.json",result)
    return result
