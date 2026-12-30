"""Compute phase directions against the actual runtime actor."""
import torch


@torch.no_grad()
def wrist_jacobian(m,x):
    """Linearize the actual loaded actor, including any opening and pouring corrections."""
    a=m.net
    activations=[]
    hook=a[1].register_forward_hook(lambda _layer,_args,h:activations.append(h))
    try:
        m.targets(x)
    finally:
        hook.remove()
    h,=activations
    v=a[2:4](h)
    w=a[4:6](v)
    j=a[6].weight[None]*(1-w.square())[:,None,:]
    j=(j@a[4].weight)*(1-v.square())[:,None,:]
    return (j@a[2].weight)*(1-h.square())[:,None,:]
