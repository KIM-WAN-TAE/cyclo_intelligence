"""Native SinglePolicy checkpoints and current-model phase-direction construction."""
from pathlib import Path
import numpy as np
import torch

from .jacobian import wrist_jacobian
from .settings import WINDOWS
from .storage import sha, read, write, npz
from policy.direct_bc.single import SinglePolicy, encode
from policy.direct_bc.train import cpu_state


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)["model"]
    m = SinglePolicy().eval()
    m.load_state_dict(saved)
    return m


def save(m, folder, meta):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.pt"
    torch.save({"model":cpu_state(m), "policy_hz":100, "reward_version":"dense_v2"}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    # Reload through the real SinglePolicy entry point.
    check = load(path)
    assert set(check.state_dict()) == set(m.state_dict())
    assert all(torch.equal(v.cpu(), check.state_dict()[k]) for k,v in m.state_dict().items())
    meta = dict(meta, sha=sha(path), training_only=True, policy_hz=100)
    write(folder/"result.json", meta, immutable=True)
    return path, meta


def init_bc(source, folder, cfg, root):
    """Only the original BC weights and original verified demonstrations enter initial state."""
    from policy.direct_bc.touch_history import RelativeHistory, RELATIVE_WIDTH
    import mujoco as mj

    folder = Path(folder)
    if (folder/"result.json").exists():
        record = read(folder/"result.json")
        assert record["parent"] == sha(source) and record["sha"] == sha(folder/"model.pt")
        return folder
    summary = read(source.parent/"summary.json")
    assert summary["sha"] == sha(source) and summary["steps"]==50000 and summary["episodes"]==48
    assert summary["scene"]==cfg["sha"] and summary["training_only"]
    original = load(source)
    m = load(source)
    m.enable_touch_history(RELATIVE_WIDTH)
    m.x_std[-15:-12]=3.
    # The BC's frozen manifest was verified under its original contact
    # implementation. Requiring the *new* contact source hash would reject
    # the very demonstrations that trained this BC. Verify the pinned
    # historical manifest and every source hash instead.
    manifest=source.parent.parent/"recovered"/"complete.json"
    assert sha(manifest)==summary["replay"]
    bank=read(manifest)
    assert bank["training_only"] and bank["scene"]==cfg["sha"] and bank["successes"]==48
    files=[]
    for name,digest in bank["records"].items():
        f=manifest.parent/(name+".json")
        assert sha(f)==digest
        row=read(f)
        assert row["contact_sha"]==bank["contact"] and row["full_reset"]
        files.append((f,row))
    assert len(files)==48
    sim_model=mj.MjModel.from_binary_path(cfg["scene"])
    qids=np.array([i for i in range(sim_model.nu)
                   if sim_model.actuator(i).name not in ("waist_yaw_joint", "neck_pitch")])
    qidx=sim_model.jnt_qposadr[sim_model.actuator_trnid[qids,0]]
    xs, ys, ts, records=[], [], [], []
    for f,r in files:
        assert r["training_only"] and r["success"] and sha(f.with_suffix(".npz"))==r["data"]
        with np.load(f.with_suffix(".npz")) as data:
            sensors=data["sensor"]; n=len(data["y"])
            ticks=np.arange(0,n,8)
            indices=ticks//4
            x=encode(sensors[indices],data["visual"],ticks,data["force"][indices],
                     data["previous"][indices],raw_clock=True)
            history=RelativeHistory(sim_model,qidx)
            extra=np.vstack([history.sample(i*4,sensors[i,:38],np.zeros(38),
                                            np.zeros((2,4,3,3))) for i in range(len(sensors))])
            full=np.c_[x,extra[indices]].astype("f")
            xs.append(full);ys.append(data["y"][ticks].astype("f"));ts.append(ticks)
            records.append({"path":str(f),"sha":sha(f),"data":r["data"]})
    x,y,t=map(np.concatenate,(xs,ys,ts))
    with torch.no_grad():
        torch.testing.assert_close(m.targets(torch.tensor(x[::20])),
                                    original.targets(torch.tensor(x[::20,:-15])),atol=0,rtol=0)
    npz(root/"demonstrations.npz",x=x,y=y,t=t)
    write(root/"demonstrations.json",{"training_only":True,"sources":records,
                                       "sha":sha(root/"demonstrations.npz")},immutable=True)
    save(m,folder,{"algorithm":"bc_relative_zero_extension","parent":sha(source),
                   "scene":cfg["sha"],"weight_updates":0,"contact_version":"free_thread_contact_v2"})
    return folder


def demo_bank(root, m, *, limit=1024, seed=0, active=None):
    from .approach import replay
    from .recovery_rules import verify_local_supervision, weights
    meta=read(root/"demonstrations.json")
    assert meta["sha"]==sha(root/"demonstrations.npz")
    with np.load(root/"demonstrations.npz") as data:
        x,y,t=data["x"],data["y"],data["t"]
        x=replay(m,x,t)
    if active:
        a,d=active
        mask=(t>=a)&(t<=d)
        if mask.any():x,y=x[mask],y[mask]
    rng=np.random.default_rng(seed)
    count=min(limit,len(x))
    ids=rng.choice(len(x),count,replace=False)
    xs=[x[ids]];ys=[y[ids]];ws=[np.ones(count)]
    # Deduplicate by position (one verified recovery per layout), with bounded total size.
    session=root/"session.json"
    strict=session.exists() and read(session)["config"].get("rule_based",False)
    catalog={n for pair in read(root/"scenes.json")["training"] for n in pair} if strict else None
    seen=set();recoveries=[];chosen={}
    for file in sorted((root/"recovery").glob("*/*.json"),reverse=True):
        if file.name=="summary.json":
            continue
        if file.parent not in chosen:
            summary=file.parent/"summary.json"
            if not summary.is_file():
                continue
            data=read(summary)
            if not data["training_only"]:
                raise ValueError("Recovery supervision must be train-only")
            chosen[file.parent]=data
        data=chosen[file.parent]
        if str(file) not in data["accepted"]:
            continue
        r=read(file)
        if strict:
            verify_local_supervision(root,file,r,data,catalog)
        elif (r.get("teacher")=="pair" and "paired_proofs" in data) or str(file) in data.get("paired_proofs",{}):
            proof=data["paired_proofs"][str(file)]
            if not proof["verified_prefix"] or proof["accepted_sha"]!=sha(file):
                raise ValueError("Unverified recovery prefix")
        if not (r.get("training_only") and r["scene"]["split"]=="train"
                and r.get("full_reset") and r.get("assisted") and r.get("completion")):
            continue
        key=tuple(r["scene"]["placement"])
        if key in seen:continue
        if sha(file.with_suffix(".npz"))!=r["data"]:raise ValueError("Recovery hash mismatch")
        with np.load(file.with_suffix(".npz")) as data:
            a,b=data["label_x"],data["label_y"]
            if strict and (len(a)!=r["recovery_frames"] or b.shape!=(len(a),36)
                           or not np.isfinite(a).all() or not np.isfinite(b).all()):
                raise ValueError("Recovery sample labels have changed")
            if len(a):
                tick=np.rint(a[:,522]*2780).astype(int)
                if hasattr(getattr(m,"focus_inputs",None),"forecast_fit") and a.shape[1]==700:
                    full=replay(m,data["x"],data["t"])
                    ids=np.searchsorted(data["t"],tick)
                    np.testing.assert_array_equal(data["t"][ids],tick)
                    a=np.c_[a,full[ids,700:]]
                else:
                    a=replay(m,a,tick)
            if active:
                tick=a[:,522]*2780
                mask=(tick>=active[0])&(tick<=active[1]);a,b=a[mask],b[mask]
            if not len(a):continue
            keep=rng.choice(len(a),min(64,len(a)),replace=False)
            xs.append(a[keep]);ys.append(b[keep]);seen.add(key)
            recoveries.append({"path":str(file),"sha":sha(file),"frames_used":len(keep)})
        if len(recoveries)>=8:break
    if recoveries:
        ws.extend(weights([r["frames_used"] for r in recoveries]))
    return (torch.tensor(np.concatenate(xs),dtype=torch.float32),
            torch.tensor(np.concatenate(ys),dtype=torch.float32),
            torch.tensor(np.concatenate(ws),dtype=torch.float32),recoveries)


def fit_contact_features(probe_files):
    """Fit causal observations against training-only pose labels at time knots."""
    options={"joints_force":np.r_[0:38,508:516,523:539],
             "relative_history":np.r_[0:38,508:516,523:539,685:700]}
    knots=np.array([200,500,725,820,1010,1165,1440,1512,1568,1600,1640,
                    1660,1700,1752,1832,1900,2000,2080,2128,2380],dtype=np.float32)
    chunks=[]
    for file in probe_files:
        r=read(file)
        assert r["training_only"] and not r["assisted"]
        with np.load(Path(file).with_suffix(".npz")) as data:
            if len(data["x"]):
                chunks.append((data["x"],data["pose"],data["t"],r["completion"]))
    if not chunks:raise RuntimeError("No sensor trajectories to calibrate")
    samples=[]
    for t in knots:
        xx=[];yy=[];good=[];groups=[]
        for i,(x,pose,ticks,win) in enumerate(chunks):
            keep=np.abs(ticks-t)<=80
            if keep.any():
                # Keep at most 16 samples per episode around each knot.
                ids=np.flatnonzero(keep)[::max(1,keep.sum()//16)][:16]
                xx.append(x[ids]);yy.append(pose[ids]);good.extend([win]*len(ids));groups.extend([i]*len(ids))
        if not xx:
            samples.append(None)
            continue
        X=np.concatenate(xx).astype(float)
        Y=(np.concatenate(yy)/np.array([3,3,4,5,5,5])).clip(-10,10)
        samples.append((X,Y,np.array(good),np.array(groups)))

    def fit(X,Y,good):
        center=np.median(X[np.array(good)],axis=0) if any(good) else np.median(X,axis=0)
        sd=np.maximum(X.std(0),.01)
        U=(X-center)/sd
        U=U.clip(-5,5)
        W=np.linalg.solve(U.T@U+np.eye(X.shape[1])*.05*max(1,len(U)),U.T@(Y-Y.mean(0)))
        return center,sd,W

    # Whole rollout groups are held out, never randomly split correlated frames.
    scores={}
    if len(chunks)>=4:
        for name,columns in options.items():
            errors=[]
            for sample in samples:
                if sample is None:continue
                X,Y,good,groups=sample
                X=X[:,columns]
                for g in np.unique(groups):
                    mask=groups!=g
                    if len(np.unique(groups[mask]))<3:continue
                    c,s,w=fit(X[mask],Y[mask],good[mask])
                    prediction=((X[~mask]-c)/s).clip(-5,5)@w+Y[mask].mean(0)
                    errors.append(float(np.abs(prediction-Y[~mask]).mean()))
            if errors:scores[name]=float(np.mean(errors))
    selected=min(scores,key=scores.get) if scores else "relative_history"
    indices=options[selected]
    centers=[];coeff=[]
    for sample in samples:
        if sample is None:
            centers.append(np.zeros((6,len(indices)),dtype=np.float32))
            coeff.append(np.zeros((6,len(indices)),dtype=np.float32))
            continue
        X,Y,good,_=sample
        center,sd,W=fit(X[:,indices],Y,good)
        centers.append(np.tile(center,(6,1)).astype("f"));coeff.append((W.T/sd).astype("f"))
    delta=np.diff(knots)
    envelopes=np.array(list(WINDOWS.values()),dtype="f")
    n=len(envelopes)
    state=dict(ticks=torch.tensor(knots),indices=torch.tensor(indices),coef=torch.tensor(np.vstack(coeff)),
                center=torch.tensor(np.vstack(centers)),scales=torch.tensor(np.stack([np.r_[delta[0],delta],
                 np.r_[delta,delta[-1]]])),envelopes=torch.tensor(envelopes),weight=torch.zeros(384,7*n))
    return state,{"selected":selected,"group_holdout_mae":scores,"probe_groups":len(chunks)}


def attach_or_expand(parent, folder, probe_files, active, cfg):
    """Append a new zero-weight envelope without changing any previous output."""
    from policy.direct_bc.contact_features import ContactFeatures
    model=load(parent)
    from .approach import replay
    probes=[]
    for f in probe_files:
        with np.load(Path(f).with_suffix(".npz")) as data:
            if len(data["x"]):probes.append(replay(model,data["x"],data["t"])[::8])
    x=torch.tensor(np.concatenate(probes),dtype=torch.float32)
    with torch.no_grad():before=model.targets(x)
    selection=None
    if not hasattr(model,"focus_inputs"):
        state,selection=fit_contact_features(probe_files)
        model.focus_inputs=ContactFeatures(state)
        model.focus_inputs.load_state_dict(state)
    old=model.focus_inputs
    env=old.envelopes.detach().cpu().numpy()
    found=np.flatnonzero(np.all(env==np.asarray(active),axis=1))
    if len(found):idx=int(found[0])
    else:
        idx=len(env)
        state={k:v.detach().clone() for k,v in old.state_dict().items()}
        state["envelopes"]=torch.cat((state["envelopes"],torch.tensor(active,dtype=torch.float32)[None]))
        prev=state["weight"]
        # Encoding stores all gates first, then six sensor columns per gate.
        signed=hasattr(old,"tilt_regression") or hasattr(old,"forecast_fit")
        free=26 if hasattr(old,"forecast_fit") else 25
        # Native signed-contact actors reserve the last three inputs for the
        # learned observer. A later phase must never shift a live sensor into it.
        if signed and (idx>=free or prev[:,free-1].count_nonzero()):
            raise ValueError("No inactive slot for an additional envelope")
        new=prev.new_zeros(prev.shape[0],28 if signed else 7*(idx+1))
        new[:,:idx]=prev[:,:idx]
        if signed:
            new[:,idx+1:free]=prev[:,idx:free-1]
            new[:,free:]=prev[:,free:]
        else:
            new[:,idx+1:idx+1+6*idx]=prev[:,idx:]
        state["weight"]=new
        model.focus_inputs=ContactFeatures(state)
        model.focus_inputs.load_state_dict(state)
    with torch.no_grad():torch.testing.assert_close(model.targets(x),before,rtol=0,atol=2e-7)
    record=read(parent.parent/"result.json")
    meta=dict(algorithm="zero_phase_adapter",parent=sha(parent),scene=cfg["sha"],
              weight_updates=0,contact_version=record["contact_version"],
              envelope=list(active),verified_observations=len(x),sensor_selection=selection)
    if hasattr(model.focus_inputs,"tilt_regression"):
        if record.get("calibration"):
            meta.update(sensor_record=str(parent.parent/"result.json"),
                        calibration_sha=sha(parent.parent/"result.json"))
        elif record.get("sensor_record"):
            meta.update(sensor_record=record["sensor_record"],calibration_sha=record["calibration_sha"])
    result,_=save(model,folder,meta)
    return result,idx


def sensor_end(features):
    if hasattr(features,"forecast_fit"):
        return 26
    if hasattr(features,"tilt_regression"):
        return 25
    return features.weight.shape[1]


def physical_directions(phase, action, rng):
    """Small physical-unit moves, with new random directions when a recipe stalls."""
    def vec(indices, values):
        v=np.zeros(36,dtype="f");v[indices]=values;return v
    millimeter=.0008;angle=np.deg2rad(.8);finger=np.deg2rad(1.0)
    wrist=0 if phase=="pour" else 18
    if action=="center":return [vec([wrist],millimeter),vec([wrist+1],millimeter)]
    if action=="depth" or action=="height":return [vec([wrist+2],millimeter),vec([wrist+2,wrist+4],[millimeter*.5,angle*.5])]
    if action=="tilt" or action=="pitch":return [vec([wrist+3],angle),vec([wrist+4],angle)]
    if action=="rotation":return [vec([wrist+5],angle),vec([wrist+4],angle)]
    if action=="lift":return [vec([20],millimeter),vec([23],angle)]
    if action=="grip":return [vec([25,28],[finger,finger]),vec([24,27,30,33],[finger]*4)]
    unit=np.array(([millimeter]*3+[angle]*3+[finger]*12)*2)
    return [rng.normal(size=36).astype("f")*unit/(36**.5) for _ in range(3)]


def phase_observed(probe_files, active):
    """Check for any measured sample inside the action envelope."""
    for path in probe_files:
        with np.load(Path(path).with_suffix(".npz")) as data:
            ticks=data["t"]
            if np.any((ticks>active[0])&(ticks<active[-1])):
                return True
    return False


def basis(parent, probe_files, phase, action, active, index, *, global_search=False):
    """Generate a new basis from the current model Jacobian; no late-policy bases."""
    m=load(parent)
    rng=np.random.default_rng(71001+index)
    inputs=[]
    from .approach import replay
    timing=[]
    for f in probe_files:
        with np.load(Path(f).with_suffix(".npz")) as d:
            t=d["t"]
            x=replay(m,d["x"],t)
            if not len(x):continue
            selected=x if global_search else x[(t>=active[0])&(t<=active[3])]
            if len(selected):inputs.append(selected)
            if action=="timing":
                ids=np.flatnonzero((t>=active[1]) & (t<=active[2]))
                if len(ids)>=2:
                    # Current policy velocity from time-adjacent train frames.
                    timing.append(np.diff(d["y"][ids,18:24],axis=0)/np.diff(t[ids])[:,None])
    if not inputs:
        raise ValueError("No probe observation reached the selected phase")
    all_x=np.concatenate(inputs);x=torch.tensor(all_x[rng.choice(len(all_x),min(128,len(all_x)),replace=False)],dtype=torch.float32)
    with torch.no_grad():
        # Analytic Jacobian of the existing single policy's three tanh layers.
        a=m.net
        j=wrist_jacobian(m,x)
        if not global_search:
            env=m.focus_inputs.envelopes.cpu().numpy()
            phase_id=int(np.flatnonzero(np.all(env==np.array(active),axis=1))[0])
            features=m.focus_inputs.encode(x)
            gate=features[:,phase_id]
            J=(j*gate[:,None,None]).mean(0).double()
            gram=J@J.T+torch.eye(36,dtype=torch.float64)*1e-4
            directions=[]
            moves=physical_directions(phase,action,rng)
            if timing:
                velocity=np.median(np.concatenate(timing),axis=0)
                moves=[]
                for first in (0,3):
                    v=velocity[first:first+3]
                    norm=np.linalg.norm(v)
                    if norm>1e-10:
                        d=np.zeros(36,dtype="f")
                        limit=.0008 if first==0 else np.deg2rad(.8)
                        d[18+first:21+first]=v*min(4.,limit/norm)
                        moves.append(d)
                if not moves:
                    moves=physical_directions(phase,"discover",rng)
            for d in moves:
                target=torch.tensor(d,dtype=torch.float64)/m.y_std.double()
                hidden=(J.T@torch.linalg.solve(gram,target)).float().clamp(-.25,.25)
                W=torch.zeros_like(m.focus_inputs.weight)
                W[:,phase_id]=hidden
                # Add a sensor-dependent alternative, beyond a pure clock offset.
                if action in ("center","depth","tilt"):
                    axis={"center":0,"depth":2,"tilt":3}[action]+(len(directions)%2 if action!="depth" else 0)
                    column=len(env)+6*phase_id+axis
                    cutoff=sensor_end(m.focus_inputs)
                    if column<cutoff and features[:,column].abs().mean()>.02:
                        gain=features[:,column].abs().mean().clamp_min(.1)
                        W[:,column]=hidden*.25/gain
                directions.append(W.cpu().numpy())
            return "focus_inputs.weight",np.stack(directions),x.numpy()
        # Unrestricted alternative: cycle among learned MLP layers. Calibrate
        # the actual output displacement by a probe, rather than importing a
        # fixed historical late-policy direction.
        key=("net.6.weight","net.4.weight","net.2.weight","net.0.weight")[index%4]
        param=m.get_parameter(key)
        before=m.targets(x)
        units=m.y_std.new_tensor(([.001]*3+[.02]*3+[.025]*12)*2)
        directions=[]
        for i in range(3):
            raw=torch.tensor(rng.normal(size=tuple(param.shape)),dtype=param.dtype)
            raw/=np.sqrt(param.shape[-1])
            original=param.clone()
            param.add_(raw,alpha=.002)
            rms=((m.targets(x)-before)/units).square().mean().sqrt()
            param.copy_(original)
            scale=float((.15/(rms+1e-9)*.002).clamp(1e-6,.01))
            directions.append((raw*scale).numpy())
        return key,np.stack(directions),x.numpy()


def recovery_direction(root,parent,key,active,observations,seed):
    """Propose a new parameter direction learned from proven recovery labels."""
    m=load(parent)
    dx,dy,w,labels=demo_bank(root,m,seed=seed,limit=128,active=(active[0],active[-1]))
    if not labels:return None,[]
    frames=sum(label["frames_used"] for label in labels)
    dx,dy,w=dx[-frames:],dy[-frames:],w[-frames:]
    m.requires_grad_(False)
    param=m.get_parameter(key)
    param.requires_grad_(True)
    units=m.y_std.new_tensor(([.001]*3+[np.deg2rad(1)]*3+[np.deg2rad(2)]*12)*2)
    error=(m.targets(dx)-dy)/units
    errors=torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error),reduction="none").mean(1)
    objective=(w*errors).sum()/w.sum()
    direction=-torch.autograd.grad(objective,param)[0]
    if key=="focus_inputs.weight":
        env=m.focus_inputs.envelopes.cpu().numpy()
        i=int(np.flatnonzero(np.all(env==np.array(active),axis=1))[0])
        keep=torch.zeros_like(direction)
        keep[:,i]=direction[:,i]
        end=sensor_end(m.focus_inputs)
        cols=slice(len(env)+6*i,min(end,len(env)+6*(i+1)))
        keep[:,cols]=direction[:,cols]
        direction=keep
    norm=direction.norm()
    if not torch.isfinite(norm) or norm<1e-9:return None,labels
    direction/=norm
    with torch.no_grad():
        x=torch.tensor(observations,dtype=torch.float32)
        base=m.targets(x)
        param.add_(direction,alpha=.01)
        rms=((m.targets(x)-base)/units).square().mean().sqrt()
        if not torch.isfinite(rms) or rms<1e-9:return None,labels
        direction*=float((.0015/rms).clamp(1e-5,.05))
    return direction.detach().numpy(),labels
