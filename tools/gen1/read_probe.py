"""Paired descriptive summaries. All births in denominator."""
from pathlib import Path
import numpy as np,json
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
b=np.random.default_rng(52).multinomial(512,[1/512]*512,5000)/512
fields='alive contact food meals harms disagreement retest reversal recent hits'.split()
def ci(x):
    return np.vstack([x.mean(0),np.quantile(b@x,[.025,.975],axis=0)]).T.round(5).tolist()
out={}
for law in ('color','order','place','time'):
    stats={}
    for f in sorted(dst.glob('probe_'+law+'_*.npz')):
        r=np.load(f)['r'].astype(float)
        a=f.stem.split('_')[-1]
        stats[a]=np.column_stack([r[:,6],r[:,13]>0,r[:,4]>r[:,1],r[:,4:6]-r[:,1:3],r[:,9:]])
    if 'veto' not in stats:continue
    print(law)
    out[law]={}
    for a,x in stats.items():
        d=ci(stats['veto']-x)
        print(a,*x.sum(0).astype(int),d[0])
        out[law][a]={'total':dict(zip(fields,x.sum(0).tolist())),'veto_minus_arm':dict(zip(fields,d))}
if sum(map(len,out.values()))==38:
    (dst/'probe.json').write_text(json.dumps(out,indent=2))
