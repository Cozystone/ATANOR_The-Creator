"""Same time history, two opposite targets at different delays, before night."""
import rung24_probe as p
from rung24_probe import *
@torch.no_grad()
def timed(x,drain,law,hidden,block):
    net,g=parent('home12');n=len(x);parts=[]
    for phase in range(3):
        for query in (25,36,47):
            # World offset 1 plus 12*phase. No time marker in the observation.
            role=((query+1)//12+phase)%3
            if role==1:continue
            c=Slots(net,n,g);c.block=bool(block)
            for beat in range(query+1):
                z=x[:,0].clone()
                cue=beat in (0,12,24)
                if not cue and beat!=query:
                    z[:,:480]=0;z[:,480]=c.r;z[:,482:491]=c.last
                a=c.act(z)
                if hidden:c.q=c.slow.key(c.h)
                if beat==query:break
                delta=0.
                if cue:
                    delta=[W.GAIN,0.,-W.HARM][((beat+1)//12+phase)%3]
                    a.fill_(4)
                dr=W.O.whole((z[:,481]+delta-drain).clamp(0,1))-W.O.whole(z[:,481])
                c.observe(a,torch.ones_like(a,dtype=torch.bool),dr)
            ha=torch.cat([c.h[:,None].expand(-1,9,-1),c.eye.expand(n,-1,-1)],2)
            near=net.fore(ha,z[:,None].expand(-1,9,-1))[:,:,480]
            b=(net.far[0].bias+c.h@net.far[0].weight[:,:128].T)[:,:,None]+c.p
            parts.append((c.q,c.S,near,b,torch.full_like(a,int(role==0)),a))
    return [torch.stack(z,1) for z in zip(*parts)]
if __name__=='__main__':
    p.replay=timed
    x,d,rates=make('time')
    for h in (0,1):
        for b in (0,1):
            z=measure('time',h,b,x,d)
            print(h,b,z.mean((0,1))[:4],flush=True)
            np.savez_compressed(dst/f'rung24_probe_timed{h}{b}.npz',rows=z,rates=rates)
