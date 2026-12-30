"""Current-parent DAPG updates, with the original action learner and adaptive weight search."""
from pathlib import Path
import numpy as np
import torch

from .storage import read, write, sha, npz
from .policy import load, save, demo_bank, basis, recovery_direction
from .rules import pair_confidence, approach_credit, approach_contrast
from .optimization import action_batch, parameter_batch

from policy.direct_bc.gpu import guide_dapg as gd, guide_ar, guide_credit


def action_rollout(job):
    try:
        return gd.rl.rollout(job)
    except ValueError as exc:
        if str(exc) not in ("Tiny U-Net produced an empty mask","Tiny U-Net mask has insufficient support"):
            raise
        row=dict(id=job["id"],scene=job["scene"],seed=job["seed"],sign=job["sign"],split="train",
                 parent=job["parent"],success=False,early_stop="detector",invalid_behavior=True)
        write(job["path"],row,immutable=True)
        return row


def action_noise(root, model, phase):
    """Calibrate the original wrist AR from actual original demonstration errors."""
    with np.load(root/"demonstrations.npz") as d:
        x,y,t=d["x"],d["y"],d["t"]
    with torch.no_grad():
        err=np.concatenate([(model.targets(torch.tensor(x[i:i+2048]))-torch.tensor(y[i:i+2048])).numpy()
                            for i in range(0,len(x),2048)])
    table=[]
    for i,(a,b) in enumerate(guide_ar.WINDOWS):
        v=err[(t>=a)&(t<b)]
        q=np.array([np.quantile(np.linalg.norm(v[:,k:k+3],axis=1),.75) for k in (0,3,18,21)])*np.array([1000.,180/np.pi]*2)
        gain=np.repeat([[.16,.16],[.72,.25],[.38,.38],[.32,1.25],[.26,1.3],[.2,.7]][i],2)
        sig=np.clip(q*gain/np.sqrt(3.),[.025,.049]*2,[.20,.18]*2)
        sig[2:]=np.maximum(sig[2:], (.15,.35) if phase=="opening" else (.35,.45))
        if i==2:sig[2:]=[.60,.42]
        if i==3:sig[2:]=[.60,.80]
        if i==4:sig[2:]=[.27,.38]
        if i==1 and phase=="pour":sig[:2]=[.25,.18]
        table.append(dict(phase=guide_ar.ROLES[i],p75=q.tolist(),sigma=sig.tolist()))
    return dict(version=guide_ar.VERSION,rho=.987,units="mm,deg per axis; bottle then cap",table=table,episodes=48)


def warmup(root,parent,names,directory,experiment,seed,index,cfg,config,guard,recover_action,*,max_steps=1):
    """Reuse the historical AR sampler and optimize against the verified batch."""
    model=load(parent)
    assert not hasattr(model,"focus_inputs"),"Action-space warmup requires unadapted native policy"
    phase=experiment["phase"]
    if not (directory/"plan.json").exists():
        ar=action_noise(root,model,phase)
        starts=[500 if phase=="grasp" else 725 if phase=="opening" else 875]*len(names)
        if config.rule_based:
            from .axis_training import exploration
            starts=exploration(index,len(names),ar)
        plan=dict(training_only=True,parent=sha(parent),scene=cfg["sha"],names=names,
                  episode_index=seed%1_000_000,seed=seed,explore_from=starts,source_step=index,
                  fresh_batch=True,wrist_ar=ar,training_reward=guide_credit.VERSION)
        write(directory/"plan.json",plan,immutable=True)
    plan=read(directory/"plan.json")
    assert plan["parent"]==sha(parent) and plan["names"]==names
    # The original sampler, with resumable independent full resets.
    guard.wait(root)
    state=torch.load(parent,map_location="cpu",weights_only=True)["model"]
    jobs=[]
    for k,name in enumerate(names):
        scene=read(name)["scene"]
        for sign in (1,-1):
            jobs.append(dict(id=f"pair_{k}_{sign}",split="train",scene=scene,sign=sign,
                             seed=49656+plan["episode_index"]*100+k,path=str(directory/f"{k:02d}_{sign}.json"),
                             state=state,apply_disturbance=True,turn_degrees=30.,reward_version="dense_v2",
                             explore_from=plan["explore_from"][k],record_behavior=True,
                             training_reward=plan["training_reward"],wrist_ar=plan["wrist_ar"],parent=plan["parent"]))
    pending=[j for j in jobs if not Path(j["path"]).exists()]
    if pending:
        for row in guard.results(root, gd.s.pool, parent, action_rollout, pending, config.workers):
            print("ACTION ROLLOUT",row.get("id"),row["success"],row.get("early_stop"),flush=True)
    rows=[read(j["path"]) for j in jobs]
    assert all(r["parent"]==plan["parent"] for r in rows)
    recover_action(rows)
    valid=[]
    for j in range(0,len(jobs),2):
        if not any(r.get("invalid_behavior") for r in rows[j:j+2]):valid.extend(jobs[j:j+2])
    blocks=gd.read_pairs(valid,{}) if valid else None
    if blocks is None:
        return None,dict(status="no_valid_action_samples",rollouts=len(rows),
                         training_completions=sum(r["success"] for r in rows),changed_pairs=0)
    guard.wait(root)
    dx,dy,_,labels=demo_bank(root,model,limit=1024,seed=seed)
    changed=sum(bool(a["success"])!=bool(b["success"]) for a,b in zip(rows[::2],rows[1::2]))
    meta=dict(algorithm="fresh_action_dapg",parent=sha(parent),scene=cfg["sha"],
              contact_version="free_thread_contact_v2",mode=phase,
              training_completions=sum(bool(r["success"]) for r in rows),changed_pairs=changed,
              rollouts=len(rows),demo_frames=len(dx),recovery_labels=labels,plan=sha(directory/"plan.json"))
    bank=[]
    if config.rule_based:
        from . import axis_training
        bank=axis_training.reference_bank(root,directory,index)
    if bank:
        metrics=axis_training.fit(model,valid,blocks,bank,dx,dy,seed,index,config.max_action_kl)
    elif max_steps>1:
        metrics=action_batch(model,blocks,dx,dy,seed,index,max_steps,config.max_action_kl,lambda:guard.wait(root))
    else:
        metrics=single_action_update(model,blocks,dx,dy,seed,index,config.max_action_kl)
        if config.rule_based:
            metrics["historical_objective"]="bootstrap_from_own_rollouts"
            metrics["local_reference_count"]=0
    meta.update(metrics)
    if not metrics["weight_updates"]:
        return None,meta
    return save(model,directory/"candidate",meta)


def single_action_update(model,blocks,dx,dy,seed,index,max_kl):
    """The original one-step experiment, including its exported KL guard."""
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    metrics=gd.optimize(model,blocks,dx,dy,seed,index,balance_demo=True,natural_rate=.075,passes=1)
    if not metrics.get("accepted"):
        return dict(weight_updates=0,status="zero_action_gradient")
    kl=float(metrics["behavior_kl"])
    scale=min(1.,np.sqrt(max_kl/max(kl,1e-12)))
    proposed={k:v.detach().clone() for k,v in model.state_dict().items()}
    # Measure the actual behavior KL after interpolation on a bounded sample.
    # Interpolating neural parameters does not guarantee the quadratic estimate.
    obs,_,loc,_,_,_=blocks
    ids=np.random.default_rng(seed).choice(len(obs),min(1024,len(obs)),replace=False)
    x=torch.tensor(obs[ids],dtype=torch.float32)
    loc=torch.tensor(loc[ids],dtype=torch.float32)
    with torch.no_grad():
        for _ in range(12):
            for key in proposed:
                if key.startswith("net.") and proposed[key].is_floating_point():
                    proposed_delta=proposed[key]-original[key]
                    model.state_dict()[key].copy_(original[key]+scale*proposed_delta)
            dist=gd.Actor(model).distribution(x)
            exported_kl=float(.5*((dist.loc-loc)/dist.scale).square().sum(-1).mean())
            if np.isfinite(exported_kl) and exported_kl<=max_kl:break
            scale*=.5
        else:
            return dict(weight_updates=0,status="action_kl_rejected")
    return dict(weight_updates=1,logp_verified=metrics["logp_verified"],raw_kl=kl,kl=exported_kl,
                step_scale=scale,policy_gain=metrics["policy_gain"])


def phase_plan(root,parent, probes, phase, action, active, index, directory, seed, names, rows, config, kind):
    key,B,obs=basis(parent,probes,phase,action,active,index,global_search=kind=="global")
    direction,labels=recovery_direction(root,parent,key,active,obs,seed)
    if direction is not None:B=np.concatenate([B,direction[None]],axis=0)
    npz(directory/"design.npz",B=B)
    sd=np.ones(len(B))*.8
    # A stagnant direction is broadened once; the independent validation gate
    # and physical step bounds remain active.
    if action=="discover":sd*=1.25
    by_name={row["source"]:row for row in rows}
    weights=[2. if by_name.get(n,{}).get("failure")==phase else 1. for n in names]
    max_kl=min(config.max_parameter_kl,.015) if config.rule_based else config.max_parameter_kl
    plan=dict(training_only=True,parent=sha(parent),names=names,seed=seed,phase=phase,action=action,
              kind=kind,window=list(active),key=key,sd=sd.tolist(),weights=weights,
              basis_sha=sha(directory/"design.npz"),max_kl=max_kl,
              recovery_direction=direction is not None,recovery_sources=labels)
    write(directory/"plan.json",plan,immutable=True)
    return plan


def phase_update(root,parent,directory,rows,plan,cfg,*,max_steps=1,check_resources=None):
    m=load(parent)
    m.requires_grad_(False)
    assert sha(directory/"design.npz")==plan["basis_sha"]
    with np.load(directory/"design.npz") as d:B=torch.tensor(d["B"])
    sd=np.asarray(plan["sd"],dtype=float)
    weighted=[];changed=0;probes=[]
    feedback=plan.get("approach_feedback")
    if feedback is not None and (feedback!="xyz_v1" or plan["action"]!="staged_seating"):
        raise ValueError("Unknown approach reward recipe")
    corrections=[]
    signed_samples=[];signed_scores=[];sample_weights=[]
    for i,(a,b) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
        assert a["source"]==b["source"]==plan["names"][i] and a["parent"]==b["parent"]==plan["parent"]
        assert a["sign"]==1 and b["sign"]==-1 and a["seed"]==b["seed"]==plan["seed"]+i
        z=np.asarray(a["parameter"])
        np.testing.assert_array_equal(z,-np.asarray(b["parameter"]))
        expected=float(-.5*np.sum((z/sd)**2)-np.log(sd*np.sqrt(2*np.pi)).sum())
        assert abs(a["logp"]-expected)<1e-8 and abs(b["logp"]-expected)<1e-8
        assert not a["assisted"] and not b["assisted"] and a["training_only"] and b["training_only"]
        # Verify actual saved commands against the exact parent plus perturbation.
        credits=[]
        saved=m.get_parameter(plan["key"]).detach().clone()
        with torch.no_grad():
            for sign,r in ((1,a),(-1,b)):
                file=directory/f"{i:02d}_{sign}.npz"
                assert sha(file)==r["data"]
                m.get_parameter(plan["key"]).copy_(saved)
                m.get_parameter(plan["key"]).add_(torch.einsum("i,ijk->jk",B.new_tensor(sign*z),B))
                with np.load(file) as f:
                    if feedback:
                        credits.append(approach_credit(r,f["motion"]))
                    x=torch.tensor(f["x"])
                    if len(x):
                        torch.testing.assert_close(m.targets(x),torch.tensor(f["y"]),atol=1e-5,rtol=1e-5)
                        probes.append(x[::4])
            m.get_parameter(plan["key"]).copy_(saved)
        changed+=int(a["completion"]!=b["completion"])
        correction=approach_contrast(credits) if feedback else 0.
        corrections.append(correction)
        contrast=.5*(a["score"]-b["score"]+correction)
        weighted.append(plan["weights"][i]*z*contrast/sd**2)
        signed_samples.extend((z,-z))
        signed_scores.extend((contrast,-contrast))
        sample_weights.extend((plan["weights"][i],)*2)
    if not probes:return None,dict(status="no_finite_training_probes",rollouts=len(rows),changed_pairs=changed)
    effects=np.asarray(weighted)
    pg=effects.sum(0)/sum(plan["weights"])
    aligned,alpha=pair_confidence(effects*sd,changed)
    if not np.isfinite(pg).all() or np.linalg.norm(pg*sd)<1e-9:
        return None,dict(status="zero_gradient",rollouts=len(rows),changed_pairs=changed,aligned=aligned,
                         training_completions=sum(r["completion"] for r in rows))
    active=None if plan["kind"]=="global" else (plan["window"][0],plan["window"][-1])
    dx,dy,w,labels=demo_bank(root,m,seed=plan["seed"],limit=1024,active=active)
    coeff=torch.zeros(len(B),requires_grad=True)
    key=plan["key"]
    target=(dy-m.y_mean)/m.y_std

    def demo_objective():
        new=m.get_parameter(key)+torch.einsum("i,ijk->jk",coeff,B)
        pred=torch.func.functional_call(m,{key:new},(dx,))
        return -.5*(((pred-target)/m.log_std.exp()).square().sum(1)*w).mean()

    dg=torch.autograd.grad(demo_objective(),coeff)[0].detach().numpy().astype(float)
    strength=.2*np.linalg.norm(pg*sd)/(np.linalg.norm(dg*sd)+1e-10)
    natural=(pg+strength*dg)*sd**2
    assert np.isfinite(natural).all() and pg@natural>0
    metrics=dict(weight_updates=1)
    if max_steps>1:
        metrics=parameter_batch(coeff,demo_objective,signed_samples,signed_scores,sample_weights,sd,strength,
                                alpha,max_steps,plan["max_kl"],check_resources)
        if not metrics["weight_updates"]:
            return None,dict(metrics,rollouts=len(rows),changed_pairs=changed,aligned=aligned)
        step=coeff.detach().numpy().astype(float)
    else:
        step=natural*min(1.,np.sqrt(2*plan["max_kl"])/max(1e-12,np.linalg.norm(natural/sd)))*alpha
    with torch.no_grad():
        obs=torch.cat(probes)
        before=m.targets(obs)
        param=m.get_parameter(key)
        original=param.clone()
        delta=torch.einsum("i,ijk->jk",B.new_tensor(step),B)
        param.add_(delta)
        change=m.targets(obs)-before
        units=m.y_std.new_tensor(([.001]*3+[np.deg2rad(1)]*3+[np.deg2rad(2)]*12)*2)
        physical=float((change/units).square().mean().sqrt())
        if not np.isfinite(physical):raise FloatingPointError("Invalid physical change")
        safety=min(1.,.8/max(1e-12,physical))
        if safety<1.:
            param.copy_(original);param.add_(delta,alpha=safety);step*=safety
        if active:
            tick=obs[:,522]*2780
            outside=(tick<active[0]-.01)|(tick>active[1]+.01)
            if outside.any():torch.testing.assert_close(m.targets(obs)[outside],before[outside],atol=2e-7,rtol=0)
        if max_steps>1:
            for _ in range(10):
                physical=float(((m.targets(obs)-before)/units).square().mean().sqrt())
                if np.isfinite(physical) and physical<=.8:break
                safety*=.5;step*=.5
                param.copy_(original);param.add_(delta,alpha=safety)
            else:
                return None,dict(status="physical_limit_rejected",rollouts=len(rows),changed_pairs=changed,aligned=aligned)
        if torch.equal(param,original):
            return None,dict(status="zero_weight_change",rollouts=len(rows),changed_pairs=changed,aligned=aligned)
    meta=dict(metrics,algorithm="fresh_parameter_dapg",parent=sha(parent),scene=cfg["sha"],contact_version="free_thread_contact_v2",
              mode=plan["phase"],action=plan["action"],kind=plan["kind"],changed_pairs=changed,
              aligned=aligned,step_scale=alpha*safety,rollouts=len(rows),training_completions=sum(r["completion"] for r in rows),
              pg=pg.tolist(),demo=dg.tolist(),demo_weight=float(strength),step=step.tolist(),
              kl=float(.5*np.sum((step/sd)**2)),logp_verified=True,physical_rms=physical,
              demo_frames=len(dx),recovery_labels=labels,plan=sha(directory/"plan.json"))
    if feedback:
        meta.update(approach_feedback=feedback,paired_entry_adjustments=corrections)
    if hasattr(getattr(m,"focus_inputs",None),"tilt_regression"):
        previous=read(parent.parent/"result.json")
        if previous.get("calibration"):
            meta.update(sensor_record=str(parent.parent/"result.json"),calibration_sha=sha(parent.parent/"result.json"))
        elif "sensor_record" in previous:
            meta.update(sensor_record=previous["sensor_record"],calibration_sha=previous["calibration_sha"])
    candidate,meta=save(m,directory/"candidate",meta)
    return candidate,meta
