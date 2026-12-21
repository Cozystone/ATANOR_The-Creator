"""Paired risk sets resampled in units of whole worlds. Empty risk sets are undefined."""
from pathlib import Path
import numpy as np,json
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
def read(tag):return np.load(dst/f'rung23_{tag}.npz')['rows'].astype(float)
def measure(t,z):
    if t in ('1','order'):
        sums=z.sum(-2)
        with np.errstate(invalid='ignore'):
            return np.stack([(sums[...,1]/sums[...,0]).mean(-1),sums[...,-1,2]/z.shape[-2]],-1)
    if t=='color':return np.stack([z[...,1].sum(-1)/z[...,2].sum(-1),z[...,0].mean(-1)],-1)
    return z.mean(-2)
def report(t,a,b):
    rng=np.random.default_rng(23882)
    def pair(u,v):return measure(t,u)-measure(t,v)
    d=[]
    for i in range(64):
        j=rng.integers(2048,size=(32,2048))
        if a.ndim==3:
            d.append(pair(a[:,j].transpose(1,0,2,3),b[:,j].transpose(1,0,2,3)))
        else:d.append(pair(a[j],b[j]))
    x=np.concatenate(d)
    return dict(score=measure(t,a),base=measure(t,b),delta=pair(a,b),undefined=(~np.isfinite(x)).sum(0),interval=np.quantile(x,[.025,.975],axis=0))
if __name__=='__main__':
    out={}
    for s in ('0','1'):
        for law in ('color','mirror'):
            a=read('b'+s+'_'+law)[:,:,:,1].mean(0)
            for i in [0,2,3,4,5,-1]:
                out[f'B{s}_{law}_{i}']=report('B',a[:,1:2],a[:,i:i+1] if i>=0 else np.full((2048,1),.5))
        for t in ('1','order','color','switch'):
            for k in (['home','homeerase','erase','learn','oracle',s+'other',s+'null',s+'empty',s+'nohand'] if t=='1' else ['home']):
                out[t+'_'+s+'on_'+k]=report(t,read(t+'_'+s+'on'),read(t+'_'+k))
            if t=='color':out[t+'_'+s+'other_home']=report(t,read(t+'_'+s+'other'),read(t+'_home'))
    def plain(x):
        if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
        if isinstance(x,np.ndarray):return plain(x.tolist())
        if isinstance(x,list):return [plain(y) for y in x]
        return x if np.isfinite(x) else None
    (dst/'rung23_results.json').write_text(json.dumps(plain(out),indent=2,allow_nan=False))
