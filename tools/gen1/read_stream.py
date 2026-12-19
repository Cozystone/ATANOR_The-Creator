import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def get(mode,name):
    return np.concatenate([np.load(root/f'stream{s}_{mode}.npz')[name] for s in [9841000,9842000]])
def interval(d):
    u=np.random.default_rng(7316).choice(d,(5000,len(d))).mean(1)
    return np.round(np.r_[d.mean(),np.quantile(u,[.025,.975])]*100,3).tolist()
report={}
for mode in ['self','none','constant','other','slow']:
    if not (root/f'stream9842000_{mode}.npz').exists():continue
    e=get(mode,'end');h=get(mode,'hist')
    if mode=='self':ref=e[:,0]
    i=np.arange(len(h));t=e[:,3].astype(int);flip=e[:,5]>0
    turns=np.isin(h[:,:,1],[2,3])&(h[:,:,4]>0)&(np.arange(h.shape[1])>=t[:,None])
    three=turns.cumsum(1)>=3
    at=three.argmax(1)+1
    ok=three.any(1)&(at<528)&flip
    good=h[:,:,2]==h[:,:,3]
    item=dict(survive=int(e[:,0].sum()),matchedDiff=interval(ref-e[:,0]),byChange=[int(e[mask,0].sum()) for mask in [~flip,flip]],
              earlyFood=int((h[:,240,5]>0).sum()),meals=int(e[:,1].sum()),harms=int(e[:,2].sum()),
              correct32=[int(good[i,t+32][mask].sum()) for mask in [~flip,flip]],
              afterThree=[int(ok.sum()),int(good[i[ok],at[ok]].sum())],
              falseEarly=int((h[:,:,2].astype(bool)&(np.arange(528)<t[:,None])).any(1).sum()),
              beforeFoodReady=int((h[i,t,6]>=8).sum()))
    print(mode,item)
    report[mode]=item
if len(report)==5:(root/'stream.json').write_text(json.dumps(report,indent=2))
