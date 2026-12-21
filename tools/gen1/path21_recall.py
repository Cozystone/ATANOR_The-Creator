from path21_learn import *
import path21_learn as bench
class Recall(Agent):
    def observe(s,a,al,dr):
        match=((s.keys*s.token[:,None]).sum(2)>.996)&s.valid[:,None]
        pred=(s.val*match).sum(1)
        err=10*dr-pred
        if s.donor=='matched':
            i=torch.where(al&s.valid&((10*dr).abs()>.15))[0]
            err[i]=err[i.roll(1)]
        elif s.donor is True:
            i=torch.where(al)[0]
            err[i]=err[i.roll(1)]
        super().observe(a,al,dr)
        # Correct recalled values on the same events as inherited writes.
        active=match&(s.r.abs()>.15)[:,None]&(s.age>0)
        if s.donor=='erase':
            s.val.masked_fill_(active,0.)
            return
        sign=s.val.sign()
        revised=(s.val+s.rate*err[:,None])*sign
        s.val=torch.where(active,sign*revised.clamp_min(0).minimum(s.val.abs()),s.val)
bench.Learn=Recall
if __name__=='__main__':
    import sys
    for r in [0.,1.]:
        print(r,run(212100,256,r,False,True).mean(0),flush=True)

