from pathlib import Path
import json,numpy as np
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
def interval(d):
    rng=np.random.default_rng(5174)
    boot=np.concatenate([rng.choice(d,(250,len(d))).mean(1) for _ in range(20)])
    return np.round([d.mean(),*np.percentile(boot,[2.5,97.5])],6).tolist()
def report(law):
    x={}
    res={}
    for p in sorted(dst.glob(law+'_*.npz')):
        k=p.stem.split('_')[1]
        raw=np.load(p)
        a=raw['rows'].astype(float)
        assert a.shape==(512,5,4) and np.isfinite(a).all()
        assert (np.diff(a[:,:,0],axis=1)<=0).all() and (np.diff(a[:,:,1:3],axis=1)>=0).all()
        x[k]=a
        res[k]=dict(seed=int(raw['seed']),alive=int(a[:,-1,0].sum()),means=a.mean(0).round(6).tolist())
    def pair(new,old):
        d=x[new][:,-1,0]-x[old][:,-1,0]
        return dict(survival=interval(d),gains=int((d>0).sum()),losses=int((d<0).sum()))
    res['range']=pair('known','random')
    assert res['range']['survival'][1]>0
    if 'learned' in x and 'noflow' in x:
        for old in ['base','noflow']:res['vs_'+old]=pair('learned',old)
    if 'fresh' in x and 'carry' in x:
        a,b=x['carry'],x['fresh']
        assert np.array_equal(a[:,0],b[:,0])
        m=a[:,0,0]>0
        r=res['transfer']=pair('carry','fresh')
        r['paired']=int(m.sum())
        for j,t in enumerate([32,64,128,288],1):
            r[str(t)]=dict(meals=interval((a-b)[m,j,1]),survival=interval((a-b)[m,j,0]),
                level=[float((v[m,j,1]-v[m,0,1]).mean()) for v in [a,b]])
    return res
if __name__=='__main__':
    results={law:report(law) for law in ['place','time','order']}
    for name,r in results.items():
        print(name,{k:v['alive'] for k,v in r.items() if 'alive' in v})
        print(r['range'],r.get('vs_base'),r.get('vs_noflow'),r.get('transfer',{}).get('64'))
    (dst/'summary.json').write_text(json.dumps(results,indent=2))
