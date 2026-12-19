from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def compare(a,b):
    x=a[:,0]-b[:,0]
    d=np.random.default_rng(947).choice(x,(5000,len(x))).mean(1)
    return [int(a[:,0].sum()),int(b[:,0].sum()),*np.round(100*np.r_[x.mean(),np.quantile(d,[.025,.975])],2).tolist()]
out={}
with np.load(root/'grow9684000_original.npz') as data:
    for t in (384,1536,3456):
        out[str(t)]=compare(data[f'keep{t}'],data[f'reset{t}'])
modes={}
for m in 'original soma fatigue flat learn miswire'.split():
    modes[m]=np.concatenate([np.load(root/f'soma{seed}_{m}.npz')['rows'] for seed in [9685100,9686100]])
    a=modes[m]
    out[m]=compare(a,modes['original'])+[int(a[:,10:12].sum()),int(a[:,1].sum()),int(a[:,2].sum())]
out['learn_vs_fatigue']=compare(modes['soma'],modes['fatigue'])
out['feedback']=compare(modes['fatigue'],modes['flat'])
for m in 'body open static rest usual'.split():
    path=root/f'nursery_{m}.npz'
    if not path.exists():continue
    with np.load(path) as data:
        a=data['child']
        out[m]=compare(data['keep'],data['reset'])+[round(float((a[:,5:]>0).sum(1).mean()),3),int(a[:,1].sum()),int(a[:,2].sum()),int(a[:,10:12].sum())]
for m in ['rest','body','open']:
    path=root/f'div_{m}.npz'
    if path.exists():
        data=np.load(path);a=data['child']
        out['div_'+m]=compare(data['keep'],data['reset'])+[round(float((a[:,5:]>0).sum(1).mean()),3),int(a[:,1].sum()),int(a[:,2].sum()),int(a[:,10:12].sum())]
for k,v in out.items():print(k,*v)
if 'usual' in out:(root/'growth.json').write_text(json.dumps(out,indent=2))
