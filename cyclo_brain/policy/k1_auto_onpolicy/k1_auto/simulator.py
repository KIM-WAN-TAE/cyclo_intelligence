"""Execute actual MuJoCo trajectories using the historical physical evaluator."""
import copy
from pathlib import Path
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .storage import sha, read, write, npz
from .rules import failure
from .settings import WINDOWS
from policy.direct_bc.gpu import guide_focus_goal90_eval_v2 as evaluation
from policy.direct_bc.gpu.guide_focus_collect import s, setup


def physical_reward(row, motion, phase):
    dose = 55 <= row["caught_ml"] <= 85
    score = (40*row["completion"] + 2*row["opened"] + 3*row["separated"]
             + 3*dose + 5*bool(row["seat"]) + 5*row["coupled"])
    cost = min(10., max(0., row["spilled_ml"]-8.)/2.) + 4*min(1.,row["overflow_ml"]) + 5*row["tipped"]
    local = 0.
    if phase in ("return","entry") and len(motion):
        near = motion[(motion[:,0]>=1550)&(motion[:,0]<=1700)]
        if len(near):
            local=3*float(np.exp(-np.linalg.norm(near[:,1:3],axis=1)/3.-near[:,4]/5.).mean())
            local-=2*float(np.clip((near[:,4]-3.)/12.,0,1).mean())
    elif phase=="pour" and row["separated"]:
        local=3*math.exp(-.5*((row["caught_ml"]-70.)/10.)**2)
    elif phase in ("turn","seal","release") and row["evidence"]:
        ev=row["evidence"]
        local=2*min(1.,ev["loaded_turn_deg"]/90.)+2*min(1.,ev["simultaneous_ticks"]/50.)
    return float(score+local-cost)


def _noise(seed, sd):
    rng=np.random.default_rng(seed)
    eta=rng.normal(size=len(sd))
    return eta*sd, float(-.5*eta@eta-np.log(sd*np.sqrt(2*np.pi)).sum())


@torch.inference_mode()
def trial(job):
    """Fresh reset with either a sampled weight direction or a verified teacher.

    During a teacher run the old evaluator receives teacher targets; the
    unassisted learner itself never observes simulator object state.
    """
    path=Path(job["path"])
    if path.exists():
        row=read(path)
        assert row["data"]==sha(path.with_suffix(".npz"))
        assert row["parent"]==job["parent"] and row["source"]==job["source"]
        return row
    parent=Path(job["model"])
    assert sha(parent)==job["parent"]
    scene=job["scene"]
    assert scene["split"]=="train"
    e,c=evaluation.minute.rl.env,evaluation.minute.rl.controller
    model=c.net
    saved=torch.load(parent,map_location="cpu",weights_only=True)["model"]
    model.load_state_dict(saved)
    key=job.get("key")
    B=torch.tensor(np.load(job["basis"])["B"]) if key else None
    if key and sha(job["basis"])!=job["basis_sha"]:
        raise ValueError("Exploration basis identity mismatch")
    sd=np.array(job.get("sd",[]))
    sign=job.get("sign",0)
    noise,logp=_noise(job["seed"],sd) if key else (np.array([]),None)
    teacher_mode=job.get("teacher")
    teacher_net=None
    teacher_fn=None
    action_pair=None
    if teacher_mode=="pair":
        assert key and job["winner_sign"] in (-1,1) and job["loser_sign"]==-job["winner_sign"]
        teacher_net=copy.deepcopy(model).eval()
        teacher_net.get_parameter(key).add_(torch.einsum("i,ijk->jk",B.new_tensor(job["winner_sign"]*noise),B))
    elif teacher_mode=="physical":
        from policy.direct_bc.gpu.guide_focus_goal90_recovery_search import recovery
        teacher_fn=recovery(job["profile"])
    elif teacher_mode=="action_pair":
        assert not key
        records=[]
        for tag in ("loser","winner"):
            file=Path(job[tag]);record=read(file.with_suffix(".json"))
            assert record["parent"]==job["parent"] and record["scene"]==scene
            assert record["trajectory_sha256"]==sha(file) and not record.get("assisted")
            assert bool(record["success"])==(tag=="winner")
            with np.load(file) as d:
                command=d["u"]*model.y_std.numpy()+model.y_mean.numpy()
                records.append((d["x"],command))
        action_pair=records
    elif teacher_mode is not None:
        raise ValueError("Unknown teacher")

    def simulate(intermediate):
        model.load_state_dict(saved)
        from .approach import width
        obs_size=width(model)
        base=model.targets
        if key:
            initial=job["loser_sign"] if teacher_mode=="pair" else sign
            model.get_parameter(key).add_(torch.einsum("i,ijk->jk",B.new_tensor(initial*noise),B))
        xs=[];ys=[];poses=[];ticks=[];lx=[];ly=[];grips=[]
        start=job.get("start",0)
        phase_window=job.get("window",(0,0,2780,3000))
        def targets(x):
            tick=e.ticks
            if teacher_mode=="pair" and start<=tick<=start+20:
                weight=.5-.5*np.cos(np.pi*(tick-start)/20.)
                mix=(1-weight)*job["loser_sign"]+weight*job["winner_sign"]
                param=model.get_parameter(key)
                param.copy_(saved[key])
                param.add_(torch.einsum("i,ijk->jk",B.new_tensor(mix*noise),B))
            result=base(x)
            if action_pair:
                (failed_x,failed_y),(_,winner_y)=action_pair
                if tick<start and tick<len(failed_y):
                    result=torch.from_numpy(failed_y[tick:tick+1])
                elif start<=tick<len(winner_y):
                    cmd=winner_y[tick]
                    if tick<start+24 and tick<len(failed_y):
                        weight=.5-.5*np.cos(np.pi*(tick-start+1)/24.)
                        cmd=(1.-weight)*failed_y[tick]+weight*cmd
                    result=torch.from_numpy(cmd[None].astype("f",copy=False))
                    if tick%4==0 and tick<min(phase_window[-1],len(failed_x)):
                        sample=x[0].numpy() if job.get("strict_prefix") else failed_x[tick]
                        lx.append(sample.copy());ly.append(result[0].numpy().copy())
            if teacher_fn:
                desired=teacher_fn(e,c,result,.65)
                if tick%4==0 and 1500<tick<1760 and not torch.equal(desired,result):
                    lx.append(x[0].numpy().copy());ly.append(desired[0].numpy().copy())
                result=desired
            if tick%4==0:
                xs.append(x[0].numpy().copy());ys.append(result[0].numpy().copy());ticks.append(tick)
                pos,rot=evaluation.minute.fixed.measured(e.data)
                poses.append(np.r_[1000*pos,Rotation.from_matrix(rot).as_rotvec()*180/np.pi])
                if 500<=tick<725:
                    pairs=evaluation.minute.rl.probe.labels[e.data.contact.geom]
                    contact=pairs[:,0]*8+pairs[:,1]
                    grips.append(bool(((contact==25)|(contact==11)).any() and ((contact==34)|(contact==20)).any()))
                if teacher_net is not None and phase_window[0]<=tick<=start:
                    lx.append(x[0].numpy().copy());ly.append(teacher_net.targets(x)[0].numpy().copy())
            return result
        old=model.__dict__.get("targets")
        model.targets=targets
        try:
            row,trace,meter,motion=evaluation.simulate(dict(scene=scene,sign=0,split="train",intermediate_pull=intermediate))
        except ValueError as exc:
            if str(exc) not in ("Tiny U-Net produced an empty mask","Tiny U-Net mask has insufficient support"):
                raise
            row=dict(steps=0,opened=False,separated=False,seat=None,task=False,evidence=None,caught_ml=0.,
                     spilled_ml=0.,early_stop="detector",tipped=False,overflow_ml=0.)
            trace=np.empty((0,6));meter=np.empty((0,10));motion=np.empty((0,7))
        finally:
            model.__dict__.pop("targets",None)
            if old is not None:model.targets=old
        row["grasp_contact_fraction"]=float(np.mean(grips)) if grips else 0.
        return (row,trace,meter,motion,np.asarray(xs,dtype="f").reshape(-1,obs_size),
                np.asarray(ys,dtype="f").reshape(-1,36),np.asarray(poses).reshape(-1,6),
                np.asarray(ticks,dtype=int),np.asarray(lx,dtype="f").reshape(-1,obs_size),
                np.asarray(ly,dtype="f").reshape(-1,36))

    for intermediate in (True,False):
        data=simulate(intermediate)
        row,trace,meter,motion,x,y,pose,t,lx,ly=data
        ev=row["evidence"];pull=None;forces=[]
        if row["task"] and ev and not evaluation.minute.fixed.score.verdict(ev) and ev["turned_in_contact"] and ev["released_ticks"]>=50 and ev["axial_advance_mm"]>0:
            again=simulate(intermediate)
            if again[0]!=row or any(not np.array_equal(a,b) for a,b in zip(data[1:],again[1:],strict=True)):
                raise RuntimeError(f"Non-reproducible physical replay: {path}")
            original=e.data.qpos.copy();tests=[]
            for load in evaluation.minute.fixed.test.RULE["loads_N"]:
                test,history=evaluation.minute.fixed.test.probe(e,load);tests.append(test);forces.append(history)
            np.testing.assert_array_equal(original,e.data.qpos)
            pull=dict(verified_replay=True,tests=tests)
        complete=evaluation.minute.verdict_at(row["steps"],row["task"],ev,pull)
        if complete or row["steps"]!=3300 or row["early_stop"] or not intermediate:break
    coupled=bool(ev and evaluation.minute.fixed.score.verdict(ev,pull=pull))
    if not complete or not teacher_mode:
        lx=np.empty((0,x.shape[1]),dtype="f");ly=np.empty((0,36),dtype="f")
    row.update(completion=complete,coupled=coupled,pull=pull,scene=scene,source=job["source"],parent=job["parent"],
               training_only=True,assisted=bool(teacher_mode),full_reset=True,sign=sign,
               seed=job["seed"],parameter=(sign*noise).tolist(),logp=logp,teacher=teacher_mode,
               stress="disturbance" in scene,recovery_frames=len(lx),teacher_profile=job.get("profile"),
               intervention_start=job.get("start"),winner_sign=job.get("winner_sign"))
    row["failure"]=failure(row)
    row["score"]=physical_reward(row,motion,job.get("phase","entry"))
    # Store phase errors independently from the target-policy training features.
    near=motion[(motion[:,0]>=1600)&(motion[:,0]<=1700)]
    if len(near):
        row["axis_scores"]={"center":float(np.median(np.linalg.norm(near[:,1:3],axis=1))/.316),
                            "depth":float(np.median(np.abs(near[:,3]))/3.028),
                            "tilt":float(np.median(near[:,4])/4.237),
                            "grip":0.}
    dose=motion[(motion[:,0]>=1400)&(motion[:,0]<=1520)]
    if len(dose):row["dose_before_entry_ml"]=float(dose[-1,5])
    entry_tick=WINDOWS["entry"][0]
    at_entry=meter[meter[:,0]==entry_tick]
    if len(at_entry):
        caught,spilled,overflow=map(float,at_entry[-1,-3:])
        row["dose_at_entry"]=dict(caught_ml=caught,spilled_ml=spilled,overflow_ml=overflow,
                                  tipped=bool(row["tipped"] and row["steps"]<=entry_tick))
    npz(path.with_suffix(".npz"),x=x,y=y,pose=pose,t=t,trace=trace,meter=meter,motion=motion,
        pull=np.asarray(forces),label_x=lx,label_y=ly)
    row["data"]=sha(path.with_suffix(".npz"))
    write(path,row,immutable=True)
    return row


def run_trials(parent, jobs, workers, guard, root, *, collection=trial):
    guard.wait(root)
    cfg=setup()
    assert cfg["sha"]
    pending=[j for j in jobs if not Path(j["path"]).exists()]
    if pending:
        for result in guard.results(root, s.pool, parent, collection, pending, workers):
            print("ROLLOUT",Path(result.get("source","")).name,result.get("failure",result.get("early_stop")),
                  "complete",result.get("completion"),flush=True)
    result=[]
    for job in jobs:
        path=Path(job["path"]);row=read(path)
        assert row["parent"]==job["parent"] and row["source"]==job["source"]
        assert row["scene"]==job["scene"] and row["training_only"] and row["full_reset"]
        assert row["seed"]==job["seed"] and row["sign"]==job["sign"]
        assert row["teacher"]==job.get("teacher") and row["data"]==sha(path.with_suffix(".npz"))
        result.append(row)
    return result


def train_jobs(parent, names, directory, seed, phase, *, basis=None, key=None, sd=None, window=None, paired=False):
    jobs=[]
    parent_sha=sha(parent)
    for i, name in enumerate(names):
        scene=read(name)["scene"]
        for sign in ((1,-1) if paired else (0,)):
            job=dict(path=str(directory/f"{i:02d}_{sign}.json"),source=name,scene=scene,model=str(parent),
                     parent=parent_sha,seed=seed+i,sign=sign,phase=phase)
            if key:job.update(key=key,basis=str(basis),basis_sha=sha(basis),sd=list(sd),window=list(window))
            jobs.append(job)
    return jobs


def evaluate(parent, scenes, split, root, workers, guard, *, count=None, baseline_source=None):
    """Use exact historical evaluator with all outputs redirected into this run."""
    setup()
    sha_id=sha(parent)
    if count is not None:scenes=list(scenes)[:count]
    directory=root/"evaluation"/sha_id/split
    directory.mkdir(parents=True,exist_ok=True)
    plan=[dict(j,path=str(directory/(j["id"]+".json")),checkpoint_sha256=sha_id,sign=0,repeats=1)
          for j in scenes]
    write(directory/"protocol.json",{"checkpoint_sha256":sha_id,"split":split,"code":evaluation.protocol_signature(),
          "rule":evaluation.minute.RULE,"jobs":[{k:j[k] for k in ("id","scene","seed")} for j in plan]},immutable=True)
    if baseline_source is not None:
        from .baseline import reuse
        count_reused=reuse(root,baseline_source,parent,directory)
        print("REUSED ORIGINAL BC BASELINE",baseline_source,count_reused,flush=True)
    pending=[j for j in plan if not Path(j["path"]).exists()]
    if pending:
        for row in guard.results(root, s.pool, parent, evaluation.evaluate, pending, workers):
            print("EVAL",split,row["id"],row["completion"],row["early_stop"],flush=True)
    rows=[]
    for j in plan:
        r=read(j["path"])
        assert r["checkpoint_sha256"]==sha_id and r["scene"]==j["scene"] and r["seed"]==j["seed"]
        assert r["validation_only"] and r["full_reset"] and not r["assisted"]
        assert r["trace"]==sha(Path(j["path"]).with_suffix(".npz"))
        rows.append(r)
    from .rules import stage_progress
    report=dict(checkpoint_sha256=sha_id,count=len(rows),completed=sum(r["completion"] for r in rows),
                normal=sum(r["completion"] and not r["stress"] for r in rows),
                stress=sum(r["completion"] and r["stress"] for r in rows),
                successful_ids=[r["id"] for r in rows if r["completion"]],
                stage_progress=list(stage_progress(rows)),validation_only=True,split=split,
                protocol=sha(directory/"protocol.json"))
    write(directory/"report.json",report,immutable=True)
    return report
