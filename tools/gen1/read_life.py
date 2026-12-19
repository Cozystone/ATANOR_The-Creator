from pathlib import Path
import numpy as np,json
dst=Path(__file__).resolve().parents[2]/'docs/gen1'
S=[9543100,9544100]
def get(seed,m):
    with np.load(dst/f'life{seed}_{m}.npz') as f:return f['z'],f['end']
rng=np.random.default_rng(1259)
B=rng.multinomial(1024,np.full(1024,1/1024),5000)/1024
def ci(x):
    return np.r_[x.mean(),np.percentile(B@x,[2.5,97.5])].round(5).tolist()
result={}
scores={}
for m in 'original mask agent agentmask agentWrong agentPlain agentRate agentRatemask agentRatePlain'.split():
    if not all((dst/f'life{j}_{m}.npz').exists() for j in S):continue
    z,e=[np.concatenate(x) for x in zip(*(get(j,m) for j in S))]
    scores[m]=e[:,0]
    alive=z[:,:,0]>0
    neck=np.isin(z[:,:,1],[5,6])&alive
    extra=(z[:,:,5]>0)&alive
    gain=neck&(z[:,:,1]!=z[:,:,9])
    r=dict(end=e.sum(0).tolist(),neck=int(neck.sum()),users=int(neck.any(1).sum()),additional=int(gain.sum()),new=int(extra.sum()),after=int((neck[:,:-1]&extra[:,1:]).sum()),delta=ci(e[:,0]-scores['original']))
    path=dst/f'shadow9543100_{m}.npz'
    if path.exists():
        x=np.load(path)['z']
        changed=(x[:,:,0]!=x[:,:,1])&alive[:512]
        r['shadow']=[int(changed.sum()),int((changed&extra[:512]).sum()),int((neck[:512,:-1]&changed[:,1:]&extra[:512,1:]).sum())]
    print(m,r)
    result[m]=r
for m in ['agent','agentRate']:
    if m+'mask' in scores:
        result[m]['interaction']=ci(scores[m]-scores['original']-scores[m+'mask']+scores['mask'])
        print(m,result[m]['interaction'])
if len(scores)==9:
    (dst/'life.json').write_text(json.dumps(result,indent=2))
