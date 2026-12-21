from rung23_slots import *
from freq15 import Triple
import vital5_smooth
def directory(r,seed):
    d=cache/f'rung23_{r}_{seed}'
    d.mkdir(exist_ok=True)
    return d
@torch.no_grad()
def collect(seed,r=1):
    net,g=parent('home12')
    folder=directory(r,seed)
    for b in range(4):
        n=512
        w=Triple(n,23100000+10000*r+100*seed+b)
        c=Slots(net,n,g)
        log=[]
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x)
            al=w.alive.clone();dr,k,_=w.step(a)
            v=torch.cat([c.h,c.q,c.S.flatten(1),c.p.flatten(1),c.keys.flatten(1),c.val,c.age,x],1)
            log.append((v.half().cpu(),torch.stack([a,10*dr,al,c.fire,c.src],1).cpu()))
            c.observe(a,al,dr)
        w.pool.shutdown()
        z,u=[torch.stack(t,1) for t in zip(*log)]
        print(seed,b,z.shape,flush=True)
        torch.save((z,u),folder/f'{b}.pt')
if __name__=='__main__':collect(int(sys.argv[1]))
