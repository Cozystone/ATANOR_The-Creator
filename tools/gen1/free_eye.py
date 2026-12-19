"""Post hoc: learn all three actions including final contact. Two observations plus outcome."""
import numpy as np
from look import dst,N,i
def run(mode,seed=22911):
    data=np.load(dst/'eye125.npz')
    r=np.round(data['r'].astype(float),5)
    # Contact is the only body act that transfers anything on the final beat.
    outcome=np.full((9,9,9,2),-.039)
    outcome[:,:,4]=r
    sym=np.array([np.unique(pair,axis=0,return_inverse=True)[1].reshape(-1) for pair in data['v']])
    rng=np.random.default_rng(seed)
    k=rng.random((N,9)).argsort(1)
    if mode=='fixed':k[:]=np.arange(9)
    # no random motor draws. Randomness is confined to scenes and fixed relabelling
    val=-.039 if mode=='cost' else 0.
    q=np.full((N,9),val)
    h=np.full((N,9,2,9),val)
    g=np.full((N,9,2,9,9),val)
    def choose(z):
        a=q.argmax(1)
        u=k[i,a]
        s=sym[u,z]
        if mode=='blind':s[:]=0
        b=h[i,a,s].argmax(1)
        c=g[i,a,s,b].argmax(1)
        return a,s,b,c,u,k[i,b],k[i,c]
    log=[]
    for t in range(2048):
        z=rng.integers(2,size=N)
        noise=rng.integers(2,size=N)
        a,s,b,c,u,v,w=choose(noise if mode=='shuffle' else z)
        d=outcome[u,v,w,z]
        g[i,a,s,b,c]+=.5*(d-g[i,a,s,b,c])
        h[i,a,s,b]+=.5*((d if mode=='return' else g[i,a,s,b].max(1))-h[i,a,s,b])
        q[i,a]+=.5*((d if mode=='return' else h[i,a,s].max(1))-q[i,a])
        if t in (0,127,511,1023,2047):log.append(np.isin(u,[5,6]).mean())
    _,_,_,_,u,l,j=choose(0)
    _,_,_,_,_,p,m=choose(1)
    intact=np.stack([outcome[u,l,j,0],outcome[u,p,m,1]],1)
    flip=np.stack([outcome[u,p,m,0],outcome[u,l,j,1]],1)
    if mode=='shuffle':intact,flip=np.c_[intact,flip],np.c_[flip,intact]
    neck=np.isin(u,[5,6])
    score=np.column_stack([neck,l!=p,(intact>0).mean(1),intact.mean(1),flip.mean(1),neck&(l!=p)&(intact>0).all(1),(flip>0).mean(1)])
    print(mode,score.mean(0).round(4),np.round(log,4),flush=True)
    return score
if __name__=='__main__':
    np.savez_compressed(dst/'free_eye.npz',**{m:run(m) for m in ['q','return','fixed','cost','blind','shuffle']})
