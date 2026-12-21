from path21_recall import *
import sys
class Native(Agent):
    def act(s,x):
        if hasattr(s,'prior'):
            far=s.net.judge(torch.cat([s.h,s.last],1),x)
            err=M.R.FADE*(s.r+far)-s.prior
            if s.donor:
                i=torch.where(s.live)[0]
                err[i]=err[i.roll(1)]
            # Recall cue and readout are unchanged. Update the signed strength
            # of each previously active association with the delayed residual.
            sign=s.val.sign()
            s.val=sign*(s.val.abs()+s.rate*sign*err[:,None]*s.credit).clamp(0,10)
        return super().act(x)
    def observe(s,a,al,dr):
        match=((s.keys*s.token[:,None]).sum(2)>.996)&s.valid[:,None]
        super().observe(a,al,dr)
        s.credit=match&(s.age>0)&(s.r.abs()>.15)[:,None]
        s.live=al
bench.Learn=Native
if __name__=='__main__':
    d=int(sys.argv[1])
    for swap in [1,0]:
        a=np.concatenate([run(212200+j,512,1.,d,swap) for j in range(4)])
        np.savez_compressed(dst/f'path21_native{swap}_{d}.npz',rows=a)
        print(swap,d,a.mean(0),flush=True)
