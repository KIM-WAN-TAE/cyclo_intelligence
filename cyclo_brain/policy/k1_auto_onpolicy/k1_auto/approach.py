"""Predict approach errors before contact using the native four-frame wrist observer."""
import numpy as np
import torch

FRAMES = np.array([1512, 1528, 1544, 1556])
TARGET = 1568
WINDOW = (1556,1567,1584,1632)


def width(m):
    return 702 if hasattr(getattr(m,"focus_inputs",None),"forecast_fit") else 700


@torch.no_grad()
def replay(m,x,t):
    """Rebuild the frozen two readings before subsampling demonstrations."""
    if width(m)==700:
        return x[:,:700]
    if x.shape[1]==702:
        return x
    extra=np.zeros((len(x),2),dtype=x.dtype)
    # The verified BC bank has stride eight, so its last available reading
    # is 1552. Never interpolate with a future observation or a different reset.
    boundaries=np.r_[0,np.flatnonzero(np.diff(t)<=0)+1,len(t)]
    for start,end in zip(boundaries[:-1],boundaries[1:],strict=True):
        clock=t[start:end]
        ids=np.searchsorted(clock,FRAMES,side="right")-1
        if min(ids)<0 or np.any(FRAMES-clock[ids]>4):
            continue
        value=m.focus_inputs.forecast(torch.tensor(x[start+ids],dtype=torch.float32)[None])
        extra[start+np.searchsorted(clock,1556):end]=value.cpu().numpy()
    return np.column_stack((x,extra))


@torch.no_grad()
def fit(m,frames,target,completed):
    """Hold out whole placements and estimate the residual from a successful approach."""
    from .contact_search import ridge, Unavailable
    if len(frames)<40 or sum(completed)<8:
        raise Unavailable("Too few independent training approaches")
    f=m.focus_inputs
    u=torch.cat((f.estimate(frames).flatten(1),frames[:,-1,f.indices]),1).double().numpy()
    outputs=np.empty_like(target)
    baseline=np.empty_like(target)
    for k in range(4):
        hold=np.arange(len(u))%4==k
        mu,sd,w,b=ridge(u[~hold],target[~hold])
        outputs[hold]=((u[hold]-mu)/sd).clip(-5,5)@w+b
        baseline[hold]=b
    skill=1-((outputs-target)**2).sum(0)/np.maximum(1.e-9,((baseline-target)**2).sum(0))
    if not np.isfinite(skill).all() or skill.min()<.40:
        raise Unavailable("Weak pre-contact prediction on unseen training layouts")
    mu,sd,w,b=ridge(u,target)
    reference=np.median(target[completed],axis=0)
    scale=np.maximum(np.std(target,axis=0),.5)
    buffer=np.vstack((np.r_[mu,0.],np.r_[sd,1.],np.c_[(w/scale).T,(b-reference)/scale]))
    return torch.tensor(buffer,dtype=torch.float32),dict(layouts=len(target),successes=int(sum(completed)),
        heldout_r2=skill.tolist(),reference_mm=reference.tolist(),scale_mm=scale.tolist(),
        ticks=FRAMES.tolist(),forecast_tick=TARGET)


@torch.no_grad()
def prepare(m,samples,*,depth=False):
    from .contact_search import install, design
    samples_x=torch.tensor(np.stack([s[1] for s in samples]),dtype=torch.float32)
    axes=[1,2] if depth else [0,1]
    target=np.stack([s[2][-1,axes] for s in samples])
    wins=np.array([s[3] for s in samples],dtype=bool)
    fit_data,stats=fit(m,samples_x[:,:4],target,wins)
    x=samples_x[:,4:]
    before=m.targets(x)
    install(m,fit_data,x.flatten(0,1),forecast=True)
    predicted=m.focus_inputs.forecast(samples_x[:,:4])
    obs=torch.cat((x,predicted[:,None].expand(-1,x.shape[1],-1)),2)
    torch.testing.assert_close(before,m.targets(obs),rtol=0,atol=2e-7)
    # The frozen two-channel buffer must command the same axes it estimates.
    stats["axes_mm"]=[["x","y","z"][i] for i in axes]
    projection=np.eye(5)[axes]
    directions=design(m,obs[:40].flatten(0,1),projection,forecast=True)
    return obs,directions,stats
