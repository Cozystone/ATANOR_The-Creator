from pathlib import Path
import numpy as np,json
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
def paired(delta):
    x=np.random.default_rng(327).choice(delta,(5000,len(delta))).mean(1)
    return np.round(np.r_[delta.mean(),np.percentile(x,[2.5,97.5])],6).tolist()
result={}
for variant,seed in [('ports',9761000),('var',9781000),('sense',9791000)]:
    def get(mode,key):
        return np.concatenate([np.load(dst/f'{variant}{j}_{mode}.npz')[key] for j in (seed,seed+1000)])
    if not (dst/f'{variant}{seed+1000}_match.npz').exists():continue
    d=result[variant]={}
    ref=get('child','end')[:,3]
    tr=get('match','traj')
    idx=np.arange(len(ref))
    target=idx%2==1
    if variant=='var':target^=idx%4>=2
    s=get('match','end')[:,0]
    for k in [1,3]:
        t=(tr[:,:,0]>=k).argmax(1)
        v=tr[idx,t,1]
        got=tr[idx,t,0]>=k
        d[str(k)]=[int(got.sum()),int(((v*ref<0)==target)[got].sum()),int(((v>0)==target)[got].sum()),float(np.median(t[got]))]
    for m in ['naive','match','constant','other','late','shift','oracle']:
        if not all((dst/f'{variant}{j}_{m}.npz').exists() for j in (seed,seed+1000)):continue
        e=get(m,'end');x=get(m,'traj')
        earliest=np.where(x[:,:,2]>0,np.arange(384),384).min(1)
        d[m]=[int(e[:,0].sum()),int((earliest<=96).sum()),round(float(earliest.mean()),2),int(e[~target,0].sum()),int(e[target,0].sum()),paired(s-e[:,0]),paired((tr[:,96,2]>0).astype(float)-(x[:,96,2]>0))]
    print(variant,d)
p=np.load(dst/'private_core.npz')
result['core']={m:[p[m].mean(0).tolist(),paired(p[m][:,2]-p['frozen'][:,2])] for m in p}
print(result['core'])
if 'late' in result.get('sense',{}):(dst/'ports.json').write_text(json.dumps(result,indent=2))
