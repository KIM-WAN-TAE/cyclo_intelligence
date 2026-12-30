"""Rules for collecting and balancing physically verified recovery supervision."""
from pathlib import Path

import numpy as np

from .pair_evidence import contrast
from .rules import failure, ready_for_entry
from .storage import read, sha


def candidates(rows, jobs, plan, *, require_dose=False):
    """Try contrastive teachers first, with support in both disturbance conditions."""
    phase=plan['phase']
    window=plan['window']
    start=min(window[-1]-21,max(window[0]+12,1564 if phase=='entry'
                                else window[0]+(window[-1]-window[0])//3))
    queues={False:[],True:[]}
    for i,(plus,minus) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
        info=contrast(plus,minus)
        if not info['completion_change']:
            continue
        win,lose=(plus,minus) if plus['completion'] else (minus,plus)
        if lose['steps']<=start+20:
            continue
        # An entry correction starts after opening. It cannot repair a lost
        # prerequisite in the identical prefix of the failed trial.
        if phase=='entry' and not (lose['opened'] and lose['separated']):
            continue
        if phase=='entry' and require_dose and not ready_for_entry(lose):
            continue
        index=2*i+1 if lose['sign']==-1 else 2*i
        item=dict(jobs[2*i],sign=0,teacher='pair',winner_sign=win['sign'],
                  loser_sign=lose['sign'],start=start,failed_trial=jobs[index]['path'])
        queues[lose['stress']].append((failure(lose)!=phase,i,item))
    normal,stress=(sorted(queues[k]) for k in (False,True))
    for i in range(max(len(normal),len(stress))):
        for group in (normal,stress):
            if i<len(group):
                yield group[i][1:]


def matches_prefix(reference, loser, start, window_start):
    """Check teachable inputs against the matching failed trajectory before intervention."""
    keep=loser['t']<=start
    n=int(keep.sum())
    window=(reference['t']>=window_start)&(reference['t']<=start)
    return (n>0 and len(reference['label_x'])>0
            and np.array_equal(reference['t'][:n],loser['t'][keep])
            and np.array_equal(reference['x'][:n],loser['x'][keep])
            and np.array_equal(reference['label_x'],reference['x'][window])
            and reference['label_y'].shape==(len(reference['label_x']),36)
            and np.isfinite(reference['label_y']).all())


def pair_proof(job,row,location):
    """Commit a training label only after the new reset reproduced the failed prefix."""
    trial=Path(job['failed_trial'])
    failed=read(trial)
    if (not all(failed[k]==row[k] for k in ('parent','source','seed','scene'))
            or not row['training_only'] or not row['assisted'] or not row['full_reset']
            or row['teacher']!='pair' or row['intervention_start']!=job['start']
            or row['winner_sign']!=job['winner_sign']
            or not failed['training_only'] or failed['scene']['split']!='train'
            or failed['assisted'] or failed['completion'] or failed['sign']!=job['loser_sign']):
        raise ValueError('Recovery does not belong to its training pair')
    loc=location.with_suffix('.npz')
    prior=trial.with_suffix('.npz')
    if sha(loc)!=row['data'] or sha(prior)!=failed['data']:
        raise ValueError('Recovery trajectory changed')
    with np.load(loc) as ref,np.load(prior) as old:
        if (len(ref['label_x'])!=row['recovery_frames']
                or not matches_prefix(ref,old,job['start'],job['window'][0])):
            return None
    return dict(failed=str(trial),failed_sha=sha(trial),accepted_sha=sha(location),
                frames=row['recovery_frames'],verified_prefix=True)


def action_proof(job,row):
    """Keep only successfully executed commands after reproducing the failed prefix."""
    location=Path(job["path"])
    trial=Path(job["loser"])
    loser=read(trial.with_suffix(".json"))
    winner=read(Path(job["winner"]).with_suffix(".json"))
    if (any(r["scene"]!=job["scene"] or r["seed"]!=job["seed"] or r["parent"]!=job["parent"]
            or r["split"]!="train" or r.get("assisted") for r in (loser,winner))
            or loser["success"] or not winner["success"] or loser["sign"]!=-winner["sign"]
            or sha(location.with_suffix(".npz"))!=row["data"] or sha(trial)!=loser["trajectory_sha256"]):
        raise ValueError("Recovery does not match its action exploration pair")
    with np.load(location.with_suffix(".npz")) as ref,np.load(trial) as old:
        start=job["start"]
        times=ref["t"][ref["t"]<start]
        picked=(start<=ref["t"])&(ref["t"]<min(job["window"][-1],len(old["x"])))
        if not (len(times)>0 and np.array_equal(old["t"][times],times)
                and np.array_equal(ref["x"][:len(times)],old["x"][times])
                and row["recovery_frames"]==len(ref["label_x"])>0
                and np.array_equal(ref["label_x"],ref["x"][picked])
                and np.array_equal(ref["label_y"],ref["y"][picked])):
            return None
    return dict(failed=str(trial.with_suffix(".json")),failed_sha=sha(trial.with_suffix(".json")),
                accepted_sha=sha(location),frames=row["recovery_frames"],verified_prefix=True)


def verify_local_supervision(root,file,row,summary,catalog):
    source=row["source"]
    if (not file.resolve().is_relative_to((root/"recovery").resolve())
            or source not in catalog or row["teacher"] not in ("pair","action_pair","physical")):
        raise ValueError("Recovery must originate from this run's training catalog")
    scene=read(source)
    if not scene["training_only"] or scene["scene"]!=row["scene"]:
        raise ValueError("Recovery does not match its generated training scene")
    if row["teacher"]=="physical":
        return
    proof=summary.get("paired_proofs",{}).get(str(file))
    if (not proof or not proof["verified_prefix"] or proof["accepted_sha"]!=sha(file)
            or proof["frames"]!=row["recovery_frames"]):
        raise ValueError("Recovery has no verified intervention prefix")
    failed=Path(proof["failed"])
    if not failed.resolve().is_relative_to((root/"rounds").resolve()) or sha(failed)!=proof["failed_sha"]:
        raise ValueError("Recovery's failed trial must be an unchanged rollout from this run")
    receipt=read(failed)
    if (any(receipt[k]!=row[k] for k in ("scene","seed","parent")) or receipt.get("assisted")
            or receipt.get("completion",receipt.get("success"))
            or sha(failed.with_suffix(".npz"))!=receipt.get("data",receipt.get("trajectory_sha256"))):
        raise ValueError("Recovery and failed trial have different provenance")


def weights(lengths):
    """Equal weight per verified placement, preserving the total replay weight."""
    weight=2*sum(lengths)/len(lengths)
    return [np.full(n,weight/n) for n in lengths]
