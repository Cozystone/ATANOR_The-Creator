"""Oracle ablation. The exact matched-object flag exists only inside this test."""
from rung24_match import *
@torch.no_grad()
def intervene(block,seed,gate):
    n=512;net,g=parent('home12')
    w=room(n,24110000,'color')
    c=cls(seed,'old' if seed else 'home',block)(net,n,g,'on')
    seen=torch.zeros_like(w.role,dtype=torch.bool)
    raw=c.reader
    log=[]
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            ok,k=now(w);matched=ok&seen[c.i,k]
            if gate:c.reader=lambda q,s:raw(q,s)*matched[:,None,None]
            a=c.act(x);al=w.alive.clone()
            dr,hit,_=w.step(a)
            ix=(hit>=0)&al&(dr.abs()>.015)
            seen[c.i[ix],hit[ix]]=True
            c.observe(a,al,dr)
            log.append(torch.stack([ix&(dr>0),w.alive],1))
    finally:w.pool.shutdown()
    z=torch.stack(log).float()
    return torch.stack([z[:,:,0].sum(0),z[-1,:,1]],1).cpu().numpy()
if __name__=='__main__':
    b=int(sys.argv[1]);rows=[]
    for i,g in [(0,False),(6,False),(6,True),(7,False),(7,True)]:
        z=intervene(b,i,g);rows.append(z);print(b,i,g,z.mean(0),flush=True)
    np.savez_compressed(dst/f'rung24_oracle{b}.npz',rows=np.stack(rows,1))
