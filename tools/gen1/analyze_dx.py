from pathlib import Path
import numpy as np
import json
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
def read(seed):
    stats={}
    paths={}
    for m in [0,1,2,3,4,5,6,7,15]:
        with np.load(dst/f'dx{seed}_{m}.npz') as data:
            r=data['rows'].astype(float)
            log=data['log'][:,:64]
        if not m:prefix=r[:,0]
        np.testing.assert_array_equal(r[:,0],prefix)
        hit=log[:,:,2]>=0
        distinct=sum(((log[:,:,1]==j)&hit).any(1).astype(float) for j in range(9))
        meals=r[:,1,1]-prefix[:,1]
        paths[m]=(log,r[:,1])
        stats[m]=np.stack([r[:,2,0],hit.any(1),hit.sum(1),distinct,meals>0,meals,r[:,1,2]-prefix[:,2],r[:,1,0]],1)
    for x,y in zip(paths[0],paths[15]):np.testing.assert_array_equal(x,y)
    return stats

fields='alive contact count distinct found meals harm alive64'.split()
def compare(s):
    b=np.random.default_rng(551).multinomial(len(s[0]),np.full(len(s[0]),1/len(s[0])),5000)/len(s[0])
    def ci(d):
        return dict(zip(fields,np.vstack([d.mean(0),np.quantile(b@d,[.025,.975],axis=0)]).T.round(5).tolist()))
    effects={str(i):ci(sum(s[m]-s[m-i] for m in range(8) if i&m)/4) for i in (1,2,4)}
    pairs={f'{i}-{j}':ci(s[i]-s[j]) for i,j in [(7,0),(7,6),(7,5),(7,3),(15,0),(15,7),(1,0),(2,0),(4,0)]}
    return dict(totals={m:dict(zip(fields,x.sum(0).astype(int).tolist())) for m,x in s.items()},factor=effects,pairs=pairs)

out={}
for seed in [6802100,7953100]:
    out[seed]=compare(read(seed))
    d=out[seed]
    for m,v in d['totals'].items():print(seed,m,*v.values())
    for k,v in {**d['factor'],**d['pairs']}.items():print(k,v['alive'],v['contact'],v['found'])
(dst/'dissect.json').write_text(json.dumps(out,indent=2))
