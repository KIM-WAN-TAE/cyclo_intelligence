"""Historical early DAPG rules calibrated entirely on this run's data."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .storage import read, sha, write


def for_schedule(root, config, requested):
    """Freeze the live phase boundary separately from the immutable BC input manifest."""
    path=root/"warmup_schedule.json"
    chosen=int(requested) if requested is not None else None
    if path.exists():
        schedule=read(path)
        rounds=schedule["action_rounds"]
        if chosen is not None and chosen!=rounds:
            raise ValueError("The action warmup boundary is already frozen for this run")
    else:
        rounds=config.warmup_max if chosen is None else chosen
        if not 1<=rounds<=110:
            raise ValueError("K1_RULE_WARMUP_ROUNDS must be between 1 and 110")
        state=root/"state.json"
        if chosen is not None and state.exists() and read(state)["rounds"]>rounds:
            raise ValueError("The run has already passed the requested warmup boundary")
        write(path,dict(action_rounds=rounds,focused_from=rounds+1),immutable=True)
    return replace(config,warmup_min=rounds,warmup_max=rounds).check()


def exploration(index, scene_count, ar):
    if scene_count!=6:
        raise ValueError("Historical action batches contain three normal/disturbed twins")
    modes=[875]*6
    if index<=8:
        modes=[1410]*6
        start=2*((index+1)%3)
        modes[start:start+2]=[875,875]
        ar["table"][1]["sigma"][:2]=[.22,.12]
    else:
        ar["table"][1]["sigma"][:2]=[.25,.18]
    ar["unbounded_exploration"]=False
    return modes


def reference_bank(root, directory, index):
    """Lock four distinct, physically valid positive rollouts from this BC experiment."""
    from policy.direct_bc.gpu.guide_verified_contact import valid

    loc=directory/"reward_reference.json"
    verified={name for pair in read(root/"scenes.json")["training"] for name in pair}
    if loc.exists():
        plan=read(loc)
        if not plan["training_only"]:
            raise ValueError("Reward references must come from training")
        recorded=plan["sources"]
    else:
        recorded=None
    candidates=[]
    if recorded is None:
        for step in range(index,max(0,index-12),-1):
            folder=root/"rounds"/f"round_{step:06d}"/"train"
            if not (folder/"plan.json").exists():
                continue
            plan=read(folder/"plan.json")
            if not(plan.get("training_only") and plan.get("fresh_batch")):
                continue
            for f in sorted(folder.glob("??_*.json")):
                row=read(f)
                if row.get("success") and row.get("seat") and row["seat"]<=2000 and not row.get("assisted"):
                    source=plan["names"][int(f.stem[:2])]
                    candidates.append(dict(path=str(f),parent=plan["parent"],source=source,data=row["trajectory_sha256"]))
    else:
        candidates=recorded
    bank,chosen=[],[]
    locations=set()
    for item in candidates:
        path=Path(item["path"])
        npz=path.with_suffix(".npz")
        row=read(path)
        scene=row["scene"]
        placement=tuple(scene["placement"])
        if placement in locations:
            continue
        if (not path.resolve().is_relative_to((root/"rounds").resolve())
                or item["source"] not in verified or scene!=read(item["source"])["scene"]
                or row["parent"]!=item["parent"] or not row["success"] or row.get("assisted")
                or not row["split"]==scene["split"]=="train" or sha(npz)!=item["data"]):
            raise ValueError("Invalid local reward reference")
        with np.load(npz) as d:
            trace=d["free_trace"]
            if len(trace)<2281 or not valid(d["state"],trace):
                continue
        bank.append((path,trace))
        chosen.append(item)
        locations.add(placement)
        if len(bank)==4:
            break
    if recorded is not None and len(bank)!=len(recorded):
        raise ValueError("Frozen reward reference changed")
    if recorded is None:
        write(loc,dict(training_only=True,sources=chosen if len(bank)==4 else []),immutable=True)
    return bank if len(bank)==4 else []


def fit(model, jobs, blocks, bank, dx, dy, seed, index, kl_limit):
    from policy.direct_bc.gpu import guide_axis_grasp, guide_axis_loss
    from policy.direct_bc.gpu.guide_axis_adapt import RelativeScale

    grip=guide_axis_grasp.reference(bank) if index>=9 else None
    slip=guide_axis_grasp.slip_reference(bank) if index>=9 else None
    paired,ticks,terms=guide_axis_loss.pairs(jobs,blocks,bank,first_hold=index>=5,
                                           grip_scale=grip,slip_scale=slip)
    if len(ticks)==0 or np.std(paired[-1])==0:
        return dict(weight_updates=0,status="no_historical_credit_contrast")
    saved={k:v.detach().clone() for k,v in model.state_dict().items()}
    for retry in range(5):
        if index>=5:
            model.net[0]=RelativeScale(model.net[0],4.)
        stats=guide_axis_loss.update(model,paired,ticks,dx,dy,seed,index-1,rate=.075*.5**retry,tilt_gain=80.)
        if index>=5:
            model.net[0]=model.net[0].export()
        if stats["behavior_kl"]<=kl_limit and stats["policy_gain"]>0:
            stats.update(kl=stats["behavior_kl"],historical_objective="relative" if index<=8 else "grip_return",
                         local_reference_count=len(bank),paired_scores=terms)
            return stats
        model.load_state_dict(saved)
    return dict(weight_updates=0,status="historical_step_outside_trust_region",logp_verified=True)
