"""Calibrate causal pre-seat feedback from the run's own unassisted training resets."""
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .storage import read, sha
from .settings import WINDOWS

KNOTS = np.arange(1580, 1620, 4)
ACTIVE = (1572, 1580, 1616, 1632)


def examples(root, parent_sha, index, excluded=(), limit=480, *, knots=KNOTS):
    """One episode per train layout, strictly before the current perturbation."""
    skip = {tuple(read(n)["scene"]["placement"]) for n in excluded}
    catalog = {name for pair in read(root/"scenes.json")["training"] for name in pair}
    for i in range(index, 0, -1):
        for f in sorted((root/"rounds"/f"round_{i:06d}"/"probe").glob("??_0.json")):
            row = read(f)
            if row["parent"] != parent_sha or not row["separated"] or row["steps"] <= knots[-1]:
                continue
            if not row["training_only"] or row["assisted"] or row["sign"] or row["source"] not in catalog:
                raise ValueError(f"Invalid training probe: {f}")
            scene = row["scene"]
            if scene["split"] != "train" or read(row["source"])["scene"] != scene:
                raise ValueError(f"Training placement identity changed: {f}")
            group = tuple(scene["placement"])
            if group in skip or not 55 <= row["dose_before_entry_ml"] <= 85:
                continue
            path = f.with_suffix(".npz")
            if sha(path) != row["data"]:
                raise ValueError(f"Probe mismatch: {f}")
            with np.load(path) as d:
                ids = np.searchsorted(d["t"], knots)
                np.testing.assert_array_equal(d["t"][ids], knots)
                x, pose = d["x"][ids,:700], d["pose"][ids]
            if not np.isfinite(pose).all() or np.linalg.norm(pose[0,:2]) > 12:
                continue
            skip.add(group)
            yield f, x, pose, row["completion"]
            limit -= 1
            if not limit:
                return


def ridge(x, target, strength=.05):
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)
    u = ((x-center)/scale).clip(-5,5)
    mean = target.mean(0)
    gram = u.T@u + len(x)*strength*np.eye(u.shape[1])
    w = np.linalg.solve(gram, u.T@(target-mean))
    return center, scale, w, mean


class Unavailable(ValueError):
    """A calibration without enough support is not an admissible exploration."""


def geometry(target, wins):
    if not wins.any():
        raise Unavailable("No successful reference in fit fold")
    reference = np.median(target[wins],axis=0)
    data = ((target-reference)/np.array([1.,1.,2.,4.,4.])).clip(-4,4)
    _,_,axes = np.linalg.svd(data.reshape(-1,5),full_matrices=False)
    # Orient each coordinate by a physical axis, independent of the SVD convention.
    axes=axes[:3]
    axes*=np.sign(axes[np.arange(3),np.abs(axes).argmax(1)])[:,None]
    return reference, data, axes


def sensors(m, samples):
    """Fit relative XY and axial error at each contact tick. Hold out entire placements."""
    x = torch.tensor(np.stack([s[1] for s in samples]), dtype=torch.float32)
    pose = np.stack([s[2] for s in samples])
    wins = np.array([s[3] for s in samples])
    if wins.sum() < 5 or len(samples)<24:
        raise Unavailable("Insufficient independent training successes")
    with torch.no_grad():
        old = m.focus_inputs.estimate(x)
        readings = torch.cat((old,x.index_select(-1,m.focus_inputs.indices)),-1).double().numpy()
    # Signed cap axis rather than the magnitude of its rotation vector (mostly twist).
    axis = Rotation.from_rotvec(np.deg2rad(pose[:,:,3:].reshape(-1,3))).as_matrix()[:,:,2]
    axis = np.rad2deg(axis.reshape(len(samples),len(KNOTS),3)[:,:,:2])
    target = np.concatenate((pose[:,:,:3],axis),-1)
    reference,data,projection=geometry(target,wins)
    fit = []
    errors = []
    baseline = []
    # Both the reference and the rotation of the error coordinates are learnt
    # inside each fold, before any held-out physics labels are scored.
    for fold in range(4):
        test=np.arange(len(samples))%4==fold
        ref,train,axes=geometry(target[~test],wins[~test])
        observed=((target[test]-ref)/np.array([1.,1.,2.,4.,4.])).clip(-4,4)
        for i in range(len(KNOTS)):
            u=readings[:,i]
            center,std,w,intercept=ridge(u[~test],train[:,i]@axes.T)
            estimate=((u[test]-center)/std).clip(-5,5)@w+intercept
            errors.append((estimate-observed[:,i]@axes.T)**2)
            baseline.append((observed[:,i]@axes.T-intercept)**2)
    for i,knot in enumerate(KNOTS):
        u=readings[:,i]
        y=data[:,i]@projection.T
        center,std,w,intercept=ridge(u,y)
        fit.append(np.vstack((np.r_[center,knot],np.r_[std,1.],np.c_[w.T,intercept])))
    error=np.concatenate(errors).mean(0)
    null=np.concatenate(baseline).mean(0)
    return torch.tensor(np.stack(fit),dtype=torch.float32), projection, dict(
        layouts=len(samples), successes=int(wins.sum()), heldout_r2=(1-error/np.maximum(null,1e-9)).tolist(),
        residual_rms=np.sqrt(error).tolist(), axes=projection.tolist(), reference=reference.tolist())


def install(m, fit, observations, *, forecast=False):
    """Use the native policy's three gated sensor columns, retaining every active parent column."""
    from policy.direct_bc.contact_features import ContactFeatures
    old=m.focus_inputs
    state={k:v.detach().clone() for k,v in old.state_dict().items()}
    weight=state["weight"]
    n=len(old.envelopes)
    if hasattr(old,"forecast_fit"):
        raise Unavailable("An active approach observer is already installed")
    if hasattr(old,"tilt_regression"):
        # A learned observer is part of the parent. Never silently change it.
        return
    with torch.no_grad():
        before=m.targets(observations)
        nonzero=weight[:,n:].reshape(len(weight),n,6).abs().sum((0,2)).nonzero().flatten().tolist()
        order=nonzero+[i for i in range(n) if i not in nonzero]
        if n+6*len(nonzero)>25 or weight.shape[1]!=7*n:
            raise Unavailable("No free causal sensor columns")
        new=weight.new_zeros(len(weight),28)
        new[:,:n]=weight[:,order]
        for j,i in enumerate(nonzero):
            new[:,n+6*j:n+6*j+6]=weight[:,n+6*i:n+6*i+6]
        state["envelopes"]=old.envelopes[order].clone()
        state["weight"]=new
        if forecast:
            state["forecast_fit"]=fit
            state["forecast_cols"]=old.indices.clone()
            observations=torch.nn.functional.pad(observations,(0,2))
        else:
            state["tilt_regression"]=fit
        m.focus_inputs=ContactFeatures(state)
        m.focus_inputs.load_state_dict(state)
        torch.testing.assert_close(m.targets(observations),before,atol=2e-7,rtol=0)


@torch.no_grad()
def design(m,x,projection,*,forecast=False):
    """Learn an inverse command map with a penalty on bottle and finger cross-talk."""
    from .jacobian import wrist_jacobian
    j=wrist_jacobian(m,x)
    units=x.new_tensor(([.00018]*3+[.002]*3+[.003]*12)+([.0005]*3+[.007]*3+[.003]*12))
    j=j.double()*(m.y_std.double()/units)[None,:,None]
    gram=torch.einsum("noi,noj->ij",j,j)/len(x)+torch.eye(j.shape[2],dtype=torch.double)*.02
    inverse=torch.linalg.solve(gram,j.mean(0).T)
    # Move the right wrist in the opposite direction of the relative error.
    # The opposite sign and a separate depth hypothesis are sampled on the same layout.
    goal=torch.zeros(5,36,dtype=torch.double)
    goal[0,18]=goal[1,19]=-.00045
    goal[2,20]=-.00065
    goal[3,22]=-np.deg2rad(.65)
    goal[4,21]=np.deg2rad(.65)
    directions=[]
    if forecast:
        # The causal observer holds two residuals. Each one needs its own
        # fresh signed trial even when one of the readings represents depth.
        axes=np.flatnonzero(np.any(projection!=0,axis=0))
        if projection.shape!=(2,5) or len(axes)!=2 or max(axes)>2 or not np.allclose(projection@projection.T,np.eye(2)):
            raise ValueError("Expected two orthogonal wrist position axes")
        # Keep the shared lateral perturbation at sample index 1 in both recipes.
        groups=[[i] for i in sorted(axes,key=lambda i:i==1)]
    else:
        groups=([0,1],[2],[3,4])
    for ids in groups:
        lift=inverse@(goal[ids]/units).T
        B=torch.zeros_like(m.focus_inputs.weight)
        B[:,26 if forecast else 25:]=(lift@torch.tensor(projection[:,ids]).T).float()
        directions.append(B.numpy())
    return np.stack(directions)


def calibrated_plan(root, parent, folder, names, probes, index, seed, cfg, config,*,depth=False):
    """Prepare a train-only direction. Only the subsequent fresh pair update changes the actor."""
    from .policy import load, save, attach_or_expand
    from .storage import write, npz

    train=folder/"train"
    identity=sha(parent)
    from . import approach
    parent_model=load(parent)
    # The round decision is immutable, including on resume from a failed fit.
    decision=folder/"decision.json"
    if decision.exists() and read(decision)["experiment"]["action"]=="staged_seating":
        from .seating import prepare
        strategy=read(decision)["experiment"].get("seat_strategy")
        return prepare(root,parent,folder,names,probes,index,seed,cfg,config,strategy=strategy)
    inputs=getattr(parent_model,"focus_inputs",None)
    earlier=not hasattr(inputs,"tilt_regression") and not hasattr(inputs,"forecast_fit")
    knots=np.r_[approach.FRAMES,1560,1564,approach.TARGET] if earlier else KNOTS
    samples=list(examples(root,identity,index,names,knots=knots))
    if not samples:raise Unavailable("No eligible historical probes")
    model=parent_model
    if not hasattr(model,"focus_inputs"):
        # A BC run can reach its first plateau before any phase has been promoted.
        train_probes=sorted((folder/"probe").glob("??_0.json"))
        if not train_probes:
            raise Unavailable("Missing training observations for initial adapter")
        if not (folder/"zero"/"result.json").exists():
            attach_or_expand(parent,folder/"zero",train_probes,WINDOWS["entry"],cfg)
        zero=folder/"zero/model.pt"
        assert read(zero.parent/"result.json")["parent"]==identity
        assert sha(zero)==read(zero.parent/"result.json")["sha"]
        model=load(zero)
    features=model.focus_inputs
    if earlier:
        observations,B,metrics=approach.prepare(model,samples,depth=depth)
        observations=observations.flatten(0,1)
        metrics["probe_digests"]=[dict(path=str(s[0]),sha=sha(s[0])) for s in samples]
    else:
        observations=torch.tensor(np.stack([s[1] for s in samples]).reshape(-1,700))
        if hasattr(features,"tilt_regression"):
            # Columns already deployed must retain their original physical meaning.
            ancestor=read(parent.parent/"result.json")
            if not ancestor.get("calibration"):
                if not ancestor.get("sensor_record") or sha(ancestor["sensor_record"])!=ancestor["calibration_sha"]:
                    raise Unavailable("No native observer with verified axes")
                ancestor=read(ancestor["sensor_record"])
            metrics=ancestor["calibration"]
            projection=np.array(metrics["axes"])
        else:
            fit,projection,metrics=sensors(model,samples)
            if not np.isfinite(metrics["heldout_r2"]).all() or min(metrics["heldout_r2"])<.10:
                raise Unavailable("Poor out-of-layout prediction")
            install(model,fit,observations)
        if not hasattr(features,"tilt_regression"):
            metrics=dict(metrics, probe_digests=[dict(path=str(s[0]),sha=sha(s[0])) for s in samples])
    record=read(parent.parent/"result.json")
    prepared=folder/"prepared"
    if (prepared/"result.json").exists():
        source=prepared/"model.pt"
        saved=read(prepared/"result.json")
        assert saved["parent"]==identity and saved["sha"]==sha(source)
        assert saved["calibration"]==metrics
    else:
        source,_=save(model,prepared,dict(algorithm="causal_seating_observer",parent=identity,
                      training_only=True,scene=cfg["sha"],contact_version=record["contact_version"],
                      weight_updates=0,calibration=metrics))
    loaded=load(source)
    with torch.no_grad():
        torch.testing.assert_close(loaded.targets(observations),load(parent).targets(observations[:,:700]),
                                   atol=2e-7,rtol=0)
    # Keep complete observation groups in the physical fit to avoid stride aliasing.
    if not earlier:
        pick=np.random.default_rng(seed).choice(len(samples),min(len(samples),40),replace=False)
        B=design(loaded,observations.view(len(samples),len(KNOTS),-1)[pick].flatten(0,1),projection)
    assert np.isfinite(B).all() and not B[:,:,:25].any()
    npz(train/"design.npz",B=B)
    flags={r["source"]:r["failure"] for r in probes}
    recipe="approach_depth" if depth else "approach_forecast"
    plan=dict(training_only=True,parent=sha(source),names=names,seed=seed,phase="entry",
              action=recipe if earlier else "sensor_alignment",kind="contact",window=list(approach.WINDOW if earlier else ACTIVE),key="focus_inputs.weight",
              sd=[.8,.8] if earlier else [.60,.42,.70],weights=[2. if flags.get(n)=="entry" else 1. for n in names],
              basis_sha=sha(train/"design.npz"),max_kl=config.max_parameter_kl,
              recovery_direction=False,recovery_sources=[],sensor_record=str(prepared/"result.json"),
              calibration_sha=sha(prepared/"result.json"))
    write(train/"plan.json",plan,immutable=True)
    print("CONTACT FIT",metrics["layouts"],"successes",metrics["successes"],"R2",metrics["heldout_r2"],flush=True)
    return source,plan


def staged_plateau(history, identity, count, probe_count):
    """Detect recurring entry sensitivity on the exact working actor's own train pairs."""
    if (not probe_count or count<2 or count*3<probe_count
            or any(h.get("promoted") for h in history[-4:])):
        return False
    # Preserve the immediate matched timing control on the next round.
    if history and history[-1].get("kind")=="contact":
        return False
    contrasts={h.get("action") for h in history[-12:]
               if h.get("parent")==identity and h.get("phase")=="entry"
               and h.get("kind")=="phase" and h.get("changed_pairs",0)>0}
    return len(contrasts)>=2


def select(root, parent, probes, history, experiment, index):
    """Select a falsifiable train intervention when conventional steps stall."""
    from .policy import load
    from .rules import failure
    from .seating import usable
    count=sum(failure(r)=="entry" for r in probes)
    # A loaded phase actor can start this intervention immediately. A raw BC
    # actor must first build its own sensor features and on-policy history.
    if history and (len(history)<6 or any(h.get("promoted") for h in history[-4:])):
        return experiment
    if not history and not count:
        return experiment
    identity=sha(parent)
    plateau=staged_plateau(history,identity,count,len(probes))
    dominant=count and count>=experiment.get("counts",{}).get(experiment["phase"],0)
    rested=not any(h.get("promoted") or h.get("kind")=="contact" for h in history[-4:])
    if not history or (count>=2 and ((dominant and rested) or plateau)):
        from .seating_feedback import select_strategy
        from .seating import has_windows
        current=load(parent)
        eligible=usable(current) or (not hasattr(current,"focus_inputs") and len(history)>=6)
        if eligible:
            strategy,evidence=select_strategy(root,identity,history,has_windows(current))
            attempts=[h for h in history[-24:] if h.get("action")=="staged_seating" and h.get("parent")==identity]
            # Both interventions can be tried, with fresh contrasts on this exact actor.
            tried=any(h.get("experiment",{}).get("seat_strategy")==strategy for h in attempts)
            if not tried and not any(h in attempts for h in history[-4:]):
                return dict(experiment,kind="contact",phase="entry",action="staged_seating",
                            seat_strategy=strategy,training_contrasts=evidence,
                            reason=("use matched training completions on this actor" if evidence
                                    else "rebuild contact direction from current train sensors"))
    if not history:return experiment
    m=load(parent)
    f=getattr(m,"focus_inputs",None)
    recent=[h for h in history[-14:] if h.get("phase")=="entry"]
    parent_id=sha(parent)
    trials=[h for h in recent if h["kind"]=="contact"]
    focus=[h for h in recent if h["kind"]!="global"]
    # A temporary side branch can separate a sensor trial from its control.
    # Only reuse the layout list after the exact same parent returns.
    compared={h.get("experiment",{}).get("matched_round") for h in recent}
    pending=next((h for h in reversed(trials) if h.get("parent")==parent_id
                  and h["round"] not in compared and index-h["round"]<=3),None)
    if pending and (pending is history[-1] or experiment["phase"]=="entry"):
        return dict(experiment,kind="phase",phase="entry",action="timing",
                    matched_round=pending["round"],
                    reason="same parent and training layouts, independent velocity perturbations")
    count=sum(failure(r)=="entry" for r in probes)
    if count<2 or count<experiment.get("counts",{}).get(experiment["phase"],0):
        return experiment
    if (experiment["kind"]=="global" and trials) or len(trials)>=3:
        return experiment
    if len(focus)>=2 and focus[-2]["kind"]=="contact":
        return experiment
    same=[h for h in trials if h.get("parent")==parent_id]
    # An accurate lateral estimate can still leave the cap suspended above
    # the thread. Test the missing approach depth once before abandoning it.
    previous=same[-1] if same else {}
    stats=previous.get("train_comparison",{}).get("totals",{})
    if (previous.get("action")=="approach_forecast" and stats.get("layouts",0)>=4
            and stats.get("wins")==0 and not any(h.get("action")=="approach_depth" for h in same)
            and not hasattr(f,"tilt_regression") and not hasattr(f,"forecast_fit")):
        return dict(experiment,kind="contact",phase="entry",action="approach_depth",
                    reason="no training completions on XY approach, compare lateral and axial residuals",
                    previous_recipe=previous["action"],calibration_reference=previous["round"])
    if len(trials)>=2 and all(not h.get("changed_pairs") for h in trials[-2:]):
        return experiment
    controls=[h["train_comparison"]["totals"] for h in recent
              if h.get("parent")==parent_id and h.get("experiment",{}).get("matched_round")
              and h.get("train_comparison")]
    if controls:
        latest=controls[-1]
        if latest["better_layouts"]>=latest["worse_layouts"]+2 and latest["extra_completions"]>=2:
            if focus and focus[-1]["action"]=="timing":
                return experiment
            return dict(experiment,kind="phase",phase="entry",action="timing",approach_only=True,
                        reason="seating timing outperformed sensor intervention across training layouts",
                        match_evidence=latest)
    if hasattr(f,"forecast_fit"):
        return experiment
    if f is not None and not hasattr(f,"tilt_regression"):
        n=len(f.envelopes)
        groups=f.weight[:,n:].reshape(len(f.weight),n,6).detach().abs().sum((0,2))
        if n+6*int(groups.count_nonzero())>25:
            return experiment
    # Insufficient data should route to a conventional direction, not halt a new BC run.
    if sum(h.get("parent")==parent_id for h in history)<4:
        return experiment
    return dict(experiment,kind="contact",phase="entry",action="sensor_alignment",
                reason="stagnant seating: train-only signed approach feedback",previous_recipe=experiment["action"])


def pair_report(rows, reference=None):
    """Compare full completions at the placement level. No validation labels."""
    pairs=[]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if (a["source"]!=b["source"] or a["seed"]!=b["seed"] or (a["sign"],b["sign"])!=(1,-1)
                or a["parent"]!=b["parent"]):
            raise ValueError("Unmatched sensor experiment")
        if any(not r["training_only"] or r["assisted"] or r["scene"]["split"]!="train" for r in (a,b)):
            raise ValueError("Only fresh autonomous training pairs are eligible")
        early=sum(r["seat"] is not None and r["seat"]<1800 for r in (a,b))
        early_wins=sum(r["seat"] is not None and r["seat"]<1800 and r["completion"] for r in (a,b))
        pairs.append(dict(name=a["source"],early_seats=early,early_completions=early_wins,wins=int(a["completion"])+int(b["completion"]),
                          seats=sum(r["seat"] is not None for r in (a,b)),
                          sign_difference=int(a["completion"])-int(b["completion"])))
    totals=dict(layouts=len(pairs),wins=sum(p["wins"] for p in pairs),
                seats=sum(p["seats"] for p in pairs),
                informative=sum(p["wins"]==1 for p in pairs))
    totals.update(early_seats=sum(p["early_seats"] for p in pairs),
                  early_completions=sum(p["early_completions"] for p in pairs))
    if reference is not None:
        old=reference["pairs"]
        if all("early_seats" in p for p in old):
            totals["extra_early_seats"]=totals["early_seats"]-sum(p["early_seats"] for p in old)
        if [p["name"] for p in pairs]!=[p["name"] for p in old]:
            raise ValueError("Contrast needs identical training layouts")
        delta=[a["wins"]-b["wins"] for a,b in zip(pairs,old,strict=True)]
        totals.update(extra_seats=sum(a["seats"]-b["seats"] for a,b in zip(pairs,old,strict=True)),
                      extra_completions=sum(delta),better_layouts=sum(v>0 for v in delta),
                      worse_layouts=sum(v<0 for v in delta))
    return dict(pairs=pairs,totals=totals,training_only=True)
