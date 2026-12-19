from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[2]/'docs/return20'
def get(k): return json.loads((root/(k+'.json')).read_text())
def ci(x):
    x=np.asarray(x)
    return np.round([x.mean(),*np.quantile(np.random.default_rng(119).choice(x,(4000,len(x))).mean(1),[.025,.975])],6)
l=get('lives')
b=np.array(l['u600']['lives'])
for k,v in l.items():
    a=np.array(v['lives'])
    print(k,ci(a[:,0]),'paired',ci(a[:,0]-b[:,0]),'mean',a.mean(0).round(5))
d=get('twins')
def cat(k):return np.concatenate([np.array(r[k]) for r in d])
v=cat('value')
keep=cat('live')&(v.std(1)>1e-4)
print('pre-live/effective/image',cat('live').sum(),keep.sum(),cat('ok').sum())
for k in l:
    def pred(f):return np.concatenate([np.array(r['pred'][k][f]) for r in d])
    a=pred('pic')[cat('ok')]
    val=pred('value')
    gap=v[np.arange(len(v)),val.argmax(1)]-v.mean(1)
    print(k,'rank',ci(pred('rank')[keep]),'top vs uniform',ci(gap[cat('live')]),'picture',a.mean(0).round(6),'gain',ci(a[:,0]-a[:,2]))
for p in get('probe'):
    print('ridge paired',ci(np.array(p['no_action'])-p['action']))
if (root/'ablate.json').exists():
    for k,v in get('ablate').items():
        a=np.array(v)
        if k=='full': np.testing.assert_array_equal(b[:,:2],a[:,:2])
        print(k,a.mean(0).round(5),ci(a[:,0]-b[:,0]))
