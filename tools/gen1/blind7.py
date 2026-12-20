"""Lifetime-only channel relations. The environment owns the permutation."""
import types
from rear2 import *
from due_order import events
import torch.nn.functional as F

class Blind(Core):
    def reset(s):
        super().reset()
        s.mean=None
        s.action_mean=s.h.new_zeros(len(s.h),9,497)
        s.n=s.h.new_zeros(len(s.h),9)
        s.good=s.h.new_zeros(len(s.h),497)
        s.e=s.good.clone()

    def act(s,x):
        if s.mean is None:
            s.mean=x.clone()
            s.prev=x.clone()
        z=F.normalize(x-s.mean,dim=1,eps=.01)
        # Empirical cross-channel coupling via the Gram matrix of past changes
        # conditioned on self-issued actions. No index or grouping information.
        delta=F.normalize(x-s.prev,dim=1,eps=.01)
        s.n+=s.last
        s.action_mean+=(delta[:,None]-s.action_mean)*s.last[:,:,None]/s.n[:,:,None].clamp_min(1)
        s.e.lerp_(z,.25)
        s.mean.lerp_(x,.04)
        s.prev=x
        if s.on in ('live','swap'):
            D=s.action_mean
            key=s.good if s.on=='live' else s.good.roll(1,0)
            relation=(D*z[:,None]).sum(2)
            effect=(D*key[:,None]).sum(2)
            change=effect*(1+relation)
            s.p=s.base+s.elig-.0
            s.p=s.p+.25*s.net.far[2].weight[:,:,None]*change[:,None]
        return super().act(x)

    def observe(s,a,al,change):
        s.last=s.eye[a]*al[:,None]
        s.r=10*change
        if s.on=='off': return
        j=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)
        s.freq.lerp_(s.last,.138303)
        s.elig.lerp_(-2.866478*j*s.freq[:,None].pow(5.158334),.302258)
        s.p=s.base+s.elig
        s.good+=s.e*s.r[:,None]

def run(arm,seed,n):
    net=birth()
    rng=torch.Generator(device=M.DEV).manual_seed(seed+818)
    order=torch.rand((n,497),device=M.DEV,generator=rng).argsort(1)
    class Interface:
        def __init__(s,*args):
            s.c=Blind(*args)
        def __getattr__(s,name):return getattr(s.c,name)
        def act(s,x):return s.c.act(x.gather(1,order))
    fn=life.__wrapped__
    sim=types.FunctionType(fn.__code__,dict(fn.__globals__,Core=Interface),argdefs=fn.__defaults__)
    with torch.no_grad():
        l,y=sim(net,None,arm,seed,n,384,None,None,True)
    i,t,w,r=events(l)
    rows=np.column_stack([np.bincount(i,r.any(1),minlength=n),np.bincount(i,minlength=n),y,l[:,:,1]])
    print(arm,len(i),r.any(1).mean(),y.mean(),flush=True)
    np.savez_compressed(dst/f'blind7_{arm}.npz',rows=rows)

if __name__=='__main__':
    run(sys.argv[1],9993100,512)
