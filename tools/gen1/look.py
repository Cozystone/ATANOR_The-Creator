"""Instrumental gaze in a deterministic physics branch table. No exploration RNG."""
from pathlib import Path
import numpy as np,json
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
N=2048
i=np.arange(N)
def test(mode,angle=125):
    d=np.load(dst/f'eye{angle}.npz')
    v,r=d['v'],d['r']
    # index exact sensory identities locally per first action, never branch labels
    symbols=np.array([np.unique(pair,axis=0,return_inverse=True)[1].reshape(-1) for pair in v])
    rng=np.random.default_rng(80312)
    keys=rng.random((N,9)).argsort(1)
    if mode=='fixed':keys[:]=np.arange(9)
    y=rng.integers(2,size=(512,N))
    noise=rng.integers(2,size=y.shape)
    offset=-.039 if mode=='cost' else 0.
    first=np.full((N,9),offset)
    q=np.full((N,9,2,9),offset)
    n=np.zeros_like(q)
    prob=np.zeros((N,9,2))
    enter=[]
    for t,z in enumerate(y):
        a=first.argmax(1)
        u=keys[i,a]
        s=symbols[u,noise[t] if mode=='shuffle' else z]
        if mode=='blind':s[:]=0
        b=q[i,a,s].argmax(1)
        delta=r[u,keys[i,b],z].astype(float)
        if mode=='cost':delta=np.round(delta,5)
        n[i,a,s,b]+=1
        rate=1/n[i,a,s,b] if mode=='mean' else .5
        q[i,a,s,b]+=rate*(delta-q[i,a,s,b])
        prob[i,a,s]+=1
        if mode in ('direct','mean'):
            first[i,a]+=rate*(delta-first[i,a]) if mode=='direct' else (delta-first[i,a])/prob[i,a].sum(1)
        elif mode=='q':
            first[i,a]+=.5*(q[i,a,s].max(1)-first[i,a])
        else:
            f=prob[i,a]
            first[i,a]=(f*q[i,a].max(2)).sum(1)/f.sum(1)
        if t in (0,31,127,511):enter.append(np.isin(u,[5,6]).mean())
    a=first.argmax(1)
    u=keys[i,a]
    neck=np.isin(u,[5,6])
    s=symbols[u].copy()
    if mode=='blind':s[:]=0
    b=keys[i[:,None],q[i[:,None],a[:,None],s].argmax(2)]
    z=np.arange(2)
    true=r[u[:,None],b,z]
    swap=r[u[:,None],b[:,::-1],z]
    if mode=='shuffle':true,swap=np.concatenate([true,swap],1),np.concatenate([swap,true],1)
    change=b[:,0]!=b[:,1]
    return np.column_stack([neck,change,neck&change,(true>0).mean(1),true.mean(1),swap.mean(1),((true>0).all(1)&neck)]),enter
if __name__=='__main__':
    out={}
    for mode in 'backup direct mean q blind shuffle fixed cost'.split():
        x,e=test(mode)
        print(mode,x.mean(0).round(4),np.round(e,3),flush=True)
        out[mode]=x
    np.savez_compressed(dst/'eyescore.npz',**out)
