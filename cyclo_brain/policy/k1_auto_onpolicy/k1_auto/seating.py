"""Train-only staged cap approach. Derive every direction from the current actor."""
from pathlib import Path
import numpy as np
import torch
from .storage import read,write,sha,npz

# Approach, first contact, axial take-up, and the start of turning at 100 Hz.
GATES=((1440,1500,1550,1590),(1512,1560,1595,1640),(1570,1620,1680,1750),(1660,1710,1765,1832))
WINDOW=(GATES[0][0],GATES[0][1],GATES[-1][2],GATES[-1][-1])


def usable(m):
    f=getattr(m,"focus_inputs",None)
    return (f is not None and f.weight.shape[1]==7*len(f.envelopes)
            and not hasattr(f,'forecast_fit') and not hasattr(f,'tilt_regression'))


@torch.no_grad()
def directions(m,x):
    """Fit separate signed, depth and tilt hypotheses; guard fingers and bottle."""
    from .jacobian import wrist_jacobian
    f=m.focus_inputs
    z=f.encode(x)
    n=len(f.envelopes)
    env=f.envelopes.cpu().numpy()
    units=x.new_tensor(([.00025]*3+[.003]*3+[.003]*12)+([.0008]*3+[.011]*3+[.003]*12))
    B=torch.zeros(4,*f.weight.shape)
    trace=[]
    for stage,window in enumerate(GATES):
        g=int(np.flatnonzero(np.all(env==window,axis=1))[0])
        ids=torch.nonzero(z[:,g]>.35,as_tuple=True)[0]
        if len(ids)<6:raise ValueError("Missing training frames for contact envelope")
        ids=ids[::max(1,len(ids)//64)][:64]
        j=wrist_jacobian(m,x[ids]).double()*(m.y_std.double()/units)[None,:,None]
        gate=z[ids,g].double()
        j=j*gate[:,None,None]
        gram=torch.einsum('noi,noj->ij',j,j)/len(ids)+torch.eye(j.shape[2],dtype=j.dtype)*.015
        inv=torch.linalg.solve(gram,torch.einsum('noi,n->io',j,gate)/len(ids))
        def axis(i,dim,displacement,reading=None):
            v=(inv[:,dim]*displacement/units[dim]).float()
            if reading is None:
                B[i,:,g]+=v
                return
            col=n+6*g+reading
            a=z[ids,col]/gate.float()
            deviation=float(a.std().clamp_min(.2))
            B[i,:,col]+=v/deviation
            B[i,:,g]-=v*float(a.median())/deviation
        if stage<=1:
            axis(0,18,-.00095,0)
            axis(0,19,-.00095,1)
        if stage in (1,2):
            axis(1,20,-.00105 if stage==1 else -.00075)
            axis(2,20,-.00050,2)
        if stage>=2:
            axis(3,22,-np.deg2rad(.65),3)
            axis(3,21,np.deg2rad(.65),4)
        trace.append(dict(gate=g,frames=len(ids),window=list(window)))
    if not torch.isfinite(B).all() or not B.flatten(1).norm(dim=1).gt(0).all():
        raise ValueError("Degenerate approach search")
    return B,trace


@torch.no_grad()
def sustained_descent(m,x):
    """Calibrate one depth parameter in mm on the current actor's own observations."""
    from .jacobian import wrist_jacobian
    f=m.focus_inputs
    env=f.envelopes.cpu().numpy()
    start,hold=[int(np.flatnonzero(np.all(env==gate,axis=1))[0]) for gate in GATES[1:3]]
    z=f.encode(x)
    ids=torch.where(z[:,start]>.90)[0]
    if len(ids)<6:
        raise ValueError("Insufficient first-contact observations")
    ids=ids[::max(1,len(ids)//96)][:96]
    units=x.new_tensor(([.0002]*3+[.002]*15)+([.0005]*3+[.003]*3+[.002]*12))
    j=wrist_jacobian(m,x[ids]).double()*m.y_std.double()[None,:,None]
    scaled=j/units[None,:,None]
    gram=torch.einsum("noi,noj->ij",scaled,scaled)/len(ids)
    gram+=torch.eye(gram.shape[0],dtype=gram.dtype)*.006
    v=torch.linalg.solve(gram,-2*scaled[:,20].mean(0))
    gate=z[ids,start].double()+.7*z[ids,hold].double()
    vertical=((j[:,20]@v)*gate).mean()
    if not torch.isfinite(vertical) or vertical>=-1.e-9:
        raise ValueError("Non-descending contact direction")
    v*=(-.001/vertical)
    B=torch.zeros_like(f.weight)
    B[:,start]=v.float()
    B[:,hold]=.7*v.float()
    if not torch.isfinite(B).all():
        raise ValueError("Invalid contact perturbation")
    return B[None],[dict(gate=start,hold=hold,hold_gain=.7,frames=len(ids),unit="mm")]


def has_windows(m):
    f=getattr(m,"focus_inputs",None)
    if f is None:return False
    env=f.envelopes.detach().cpu().numpy()
    return all(np.any(np.all(env==gate,axis=1)) for gate in GATES)


def prepare(root,parent,folder,names,probes,index,seed,cfg,config,*,strategy=None):
    from . import policy
    from .contact_search import Unavailable
    train=folder/'train'
    model=policy.load(parent)
    identity=sha(parent)
    files=sorted((folder/'probe').glob('??_0.json'))
    if not files:raise Unavailable("No pre-perturbation sensor traces")
    allowed={name for pair in read(root/'scenes.json')['training'] for name in pair}
    if not set(names)<=allowed:raise ValueError("Invalid training catalog")
    frames=[]
    for path in files:
        row=read(path)
        if (not row['training_only'] or row['assisted'] or row['sign'] or row['parent']!=identity
                or row['source'] not in allowed or row['scene']['split']!='train'
                or read(row['source'])['scene']!=row['scene'] or sha(path.with_suffix('.npz'))!=row['data']):
            raise ValueError('Invalid phase observation')
        with np.load(path.with_suffix('.npz')) as d:
            ids=(d['t']>=WINDOW[0])&(d['t']<=WINDOW[-1])
            if ids.any():frames.append(d['x'][ids])
    if not frames:raise Unavailable("No probe reached cap approach")
    x=torch.tensor(np.concatenate(frames),dtype=torch.float32)
    with torch.no_grad():before=model.targets(x)
    source=parent
    if not hasattr(model,"focus_inputs"):
        # Bootstrap the observation encoder only from this run's fresh BC probes.
        from .settings import WINDOWS
        zero=folder/"zero"
        if (zero/'result.json').exists():
            source=zero/'model.pt'
            record=read(zero/'result.json')
            assert record['parent']==identity and record['sha']==sha(source)
        else:
            source,_=policy.attach_or_expand(parent,zero,files,WINDOWS["entry"],cfg)
        model=policy.load(source)
    if not usable(model):raise Unavailable("Staged search needs the native phase encoder")
    from .seating_feedback import DEPTH, COMBINED, local_evidence, choose
    # Freeze the trial before any parameter exploration, including older
    # controller decisions made before a paired report was available.
    note=folder/"contact_procedure.json"
    if note.exists():
        recipe=read(note)
        if recipe["parent"]!=identity or (strategy and recipe["strategy"]!=strategy):
            raise ValueError("Contact choice no longer matches the frozen actor")
        strategy=recipe["strategy"]
    else:
        evidence={}
        if strategy is None:
            default=COMBINED if has_windows(model) else DEPTH
            evidence=local_evidence(root,identity)
            strategy=choose(evidence,default)
        elif (folder/"decision.json").exists():
            evidence=read(folder/"decision.json")["experiment"].get("training_contrasts",{})
        recipe=dict(parent=identity,strategy=strategy,training_only=True,evidence=evidence)
        write(note,recipe,immutable=True)
    if strategy not in (DEPTH,COMBINED):
        raise ValueError("Unknown contact experiment")
    for i,gate in enumerate(GATES):
        if np.any(np.all(model.focus_inputs.envelopes.detach().numpy()==gate,axis=1)):continue
        adapter=folder/f"stage_{i}"
        if (adapter/'result.json').exists():
            meta=read(adapter/'result.json')
            assert meta["parent"]==sha(source) and meta["envelope"]==list(gate)
            source=adapter/'model.pt'
            assert sha(source)==meta['sha']
        else:
            source,_=policy.attach_or_expand(source,adapter,files,gate,cfg)
        model=policy.load(source)
    with torch.no_grad():torch.testing.assert_close(model.targets(x),before,atol=2.e-7,rtol=0)
    try:
        # Separate depth before combining competing centring and tilt gradients.
        # Existing four-window actors already have a full contact controller.
        depth_first=strategy==DEPTH
        B,trace=sustained_descent(model,x) if depth_first else directions(model,x)
    except ValueError as exc:
        raise Unavailable(str(exc)) from exc
    calibration=dict(training_only=True,stages=trace,probes=[dict(sha=sha(file)) for file in files])
    prepared=folder/'prepared'
    if (prepared/'result.json').exists():
        source=prepared/'model.pt'
        meta=read(prepared/'result.json')
        assert meta['parent']==identity and sha(source)==meta['sha'] and meta['calibration']==calibration
    else:
        source,_=policy.save(model,prepared,dict(algorithm='neutral_seating_windows',parent=identity,
                      scene=cfg['sha'],training_only=True,contact_version=read(parent.parent/'result.json')['contact_version'],
                      weight_updates=0,calibration=calibration))
    with torch.no_grad():torch.testing.assert_close(policy.load(source).targets(x),before,atol=2.e-7,rtol=0)
    npz(train/'design.npz',B=B.numpy())
    by_name={p['source']:p['failure'] for p in probes}
    plan=dict(training_only=True,parent=sha(source),names=names,seed=seed,phase='entry',action='staged_seating',
              kind='contact',window=list(WINDOW),key='focus_inputs.weight',sd=[.65,.70,.45,.55],
              weights=[2. if by_name.get(s)=='entry' else 1. for s in names],
              basis_sha=sha(train/'design.npz'),max_kl=config.max_parameter_kl,
              recovery_direction=False,recovery_sources=[],sensor_record=str(prepared/'result.json'),
              calibration_sha=sha(prepared/'result.json'))
    plan["seat_strategy"]=strategy
    plan["procedure_sha"]=sha(note)
    if depth_first:
        plan.update(sd=[1.05],window=[GATES[1][0],GATES[1][1],GATES[2][2],GATES[2][3]],
                    intervention="sustained_descent_v1")
    # Frozen plans retain their prior scoring method across a resume.
    from . import learner
    if hasattr(learner,"approach_credit"):
        plan["approach_feedback"]="xyz_v1"
    write(train/'plan.json',plan,immutable=True)
    print('SEATING DIRECTIONS',trace,flush=True)
    return source,plan
