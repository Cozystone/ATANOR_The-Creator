"""Fresh E22 counterbalanced B cues, no fitting."""
from rung28 import *
@torch.no_grad()
def collect():
    net,g=parent('home12')
    for law in ('color','place'):
        rows=[]
        for j in range(20):
            n=512;w=room(n,30110000+100*j+int(law=='place'),law)
            c=cls(0,'home',0)(net,n,g,'on')
            cues=torch.zeros(n,2,497,device=M.DEV)
            picked=torch.zeros(n,2,device=M.DEV,dtype=torch.bool)
            idx=torch.arange(n,device=M.DEV)
            try:
                for t in range(384):
                    x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
                    a=c.act(x);al=w.alive.clone()
                    if law=='place':order=w.box[:,:,0].argsort(1).argsort(1)
                    dr,k,_=w.step(a)
                    ok=(k>=0)&al
                    if law=='color':
                        side=torch.zeros_like(k);ok&=(x[:,481]>.15)&(x[:,481]<.69)
                    else:
                        pos=order[idx,k.clamp_min(0)];side=pos//2
                        ok&=(pos!=1)&(dr.abs()>.015)
                    use=ok&~picked[idx,side]
                    assert (a[use]==4).all()
                    picked[idx[use],side[use]]=True
                    cues[idx[use],side[use]]=x[use]
                    c.observe(a,al,dr)
            finally:w.pool.shutdown()
            if law=='color':cues=cues[picked[:,0]]
            else:
                cues=cues[picked.all(1)]
                cues[:,1,480:]=cues[:,0,480:];cues[:,:,480]=0;cues[:,:,481]=.45
                pic=cues[:,:,:480].reshape(-1,2,3,160)
                pic.copy_(pic.mean(2,keepdim=True).expand_as(pic).clone())
            drain=w.drain;del w
            rows.append(cues.cpu())
            print(law,j,sum(map(len,rows)),flush=True)
            if sum(map(len,rows))>=2048:break
        assert sum(map(len,rows))>=2048
        torch.save((torch.cat(rows)[:2048],drain),cache/f'rung30_{law}.pt')
if __name__=='__main__':collect()


