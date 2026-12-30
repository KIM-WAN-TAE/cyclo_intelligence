"""Reuse one verified rollout batch within its original behavior trust region."""
import math

import numpy as np
import torch

from policy.dapg.natural_gradient import conjugate_gradient
from policy.direct_bc.gpu import guide_dapg as gd, guide_entry


def effective_fraction(ratio):
    ratio=ratio.double()
    return float(ratio.mean().square()/ratio.square().mean())


def refine(parameter,direction,measure,max_steps,kl_limit,check_resources):
    """Accept only improvements measured against the same collection policy."""
    with torch.no_grad():
        initial=previous=measure()
    accepted=0
    reason="step_limit"
    for step in range(max_steps):
        if step%4==0:check_resources()
        update=direction().detach()
        if not torch.isfinite(update).all():
            reason="nonfinite_direction"
            break
        with torch.no_grad():
            start=parameter.clone()
            for attempt in range(10):
                parameter.copy_(start+update*(.5**attempt))
                objective,policy,kl,ess=measure()
                if (all(math.isfinite(v) for v in (objective,policy,kl,ess)) and kl<=kl_limit
                        and ess>=.5 and objective>previous[0]+1e-7 and policy>=initial[1]-1e-7):
                    previous=(objective,policy,kl,ess)
                    accepted+=1
                    break
            else:
                parameter.copy_(start)
                reason="no_improving_step_within_limits"
                break
    return dict(weight_updates=accepted,optimization_step_limit=max_steps,optimization_stop=reason,
                policy_gain=previous[1]-initial[1],kl=previous[2],effective_sample_fraction=previous[3])


def action_batch(model,blocks,dx,dy,seed,index,max_steps,kl_limit,check_resources):
    """Repeat DAPG natural-gradient steps on the saved AR behavior batch."""
    obs,actions,loc,logp,stage,adv=blocks
    rng=np.random.default_rng(seed)
    weights=gd.dense_v2.SAMPLE_WEIGHTS[stage]
    ids=rng.choice(len(obs),min(4096,len(obs)),replace=False,p=weights/weights.sum())
    audit=rng.choice(len(obs),min(1024,len(obs)),replace=False)
    x,u,mean,lp,adv=[torch.as_tensor(a[ids],dtype=torch.float32) for a in (obs,actions,loc,logp,adv)]
    check_x=torch.as_tensor(obs[audit],dtype=torch.float32)
    check_mean=torch.as_tensor(loc[audit],dtype=torch.float32)
    actor=gd.Actor(model)
    target=(dy-model.y_mean)/model.y_std
    with torch.no_grad():
        behavior=actor.distribution(x)
        actual=torch.distributions.Normal(mean,behavior.scale).log_prob(u).sum(-1)
        torch.testing.assert_close(actual,lp,rtol=2e-6,atol=.0001)
        assert float(((behavior.loc-mean)/behavior.scale).abs().max())<.05
    if not adv.std()>0:
        return dict(weight_updates=0,optimization_step_limit=max_steps,optimization_stop="zero_action_gradient")
    weight,_=guide_entry.demo_scale(actor,x,u,adv,dx,target,lp,.0001+.0009*.98**index)
    advantage=(adv-adv.mean())/adv.std()

    def measure():
        dist=actor.distribution(x)
        ratio=(dist.log_prob(u).sum(-1)-lp).exp()
        policy=(ratio*advantage).mean()
        demo=actor.distribution(dx).log_prob(target).sum(-1).mean()
        empirical_kl=.5*((dist.loc-mean)/dist.scale).square().sum(-1).mean()
        audit_dist=actor.distribution(check_x)
        audit_kl=.5*((audit_dist.loc-check_mean)/audit_dist.scale).square().sum(-1).mean()
        return float(policy+weight*demo),float(policy),float(torch.maximum(empirical_kl,audit_kl)),effective_fraction(ratio)

    def direction():
        dist=actor.distribution(x)
        log_probability=dist.log_prob(u).sum(-1)
        ratio=(log_probability.detach()-lp).exp()
        demo=actor.distribution(dx).log_prob(target).sum(-1).mean()
        objective=(ratio*advantage*log_probability).mean()+weight*demo
        gradient=torch.autograd.grad(objective,actor.weight)[0].detach()
        dist=actor.distribution(x)
        fisher_loss=.5*((dist.loc-dist.loc.detach())/dist.scale).square().sum(-1).mean()
        first=torch.autograd.grad(fisher_loss,actor.weight,create_graph=True)[0]

        def product(vector):
            return torch.autograd.grad(first.dot(vector),actor.weight,retain_graph=True)[0].detach()+.001*vector

        return .075*conjugate_gradient(product,gradient,iterations=10)

    result=refine(actor.weight,direction,measure,max_steps,kl_limit,check_resources)
    if result["weight_updates"]:
        model.net.load_state_dict(actor.unpack())
    return dict(result,logp_verified=True)


def parameter_batch(coeff,demo_objective,signed_samples,signed_scores,weights,sd,strength,alpha,max_steps,kl_limit,
                    check_resources):
    """Refine the mean of the fixed parameter exploration distribution."""
    samples=torch.as_tensor(np.asarray(signed_samples)/sd,dtype=coeff.dtype)
    scores=torch.as_tensor(signed_scores,dtype=coeff.dtype)
    sample_weights=torch.as_tensor(weights,dtype=coeff.dtype)
    spread=torch.as_tensor(sd,dtype=coeff.dtype)

    def terms():
        normalized=coeff/spread
        kl=.5*normalized.square().sum()
        ratio=(samples@normalized-kl).exp()
        policy=(ratio*scores*sample_weights).sum()/sample_weights.sum()
        return policy+strength*demo_objective(),policy,kl,ratio

    def measure():
        objective,policy,kl,ratio=terms()
        return float(objective),float(policy),float(kl),effective_fraction(ratio)

    def direction():
        objective,*_=terms()
        return alpha*spread.square()*torch.autograd.grad(objective,coeff)[0]

    return refine(coeff,direction,measure,max_steps,kl_limit*alpha**2,check_resources)
