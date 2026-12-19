"""Paired life bootstrap and negative control. The same unit is used for each averaging row."""
from pathlib import Path
import json,numpy as np
folder=Path(__file__).resolve().parents[2]/'docs/wall1'
def get(k):return json.loads((folder/(k+'.json')).read_text())
def ci(x):
    x=np.array(x)
    return np.round([x.mean(),*np.quantile(np.random.default_rng(6701).choice(x,(5000,len(x))).mean(1),[.025,.975])],6)
for seed in ('620100','624100','628100'):
    if not (folder/('base'+seed+'.json')).exists():continue
    b=np.array(get('base'+seed))
    print(seed,'base',b.mean(0))
    for k,bad in [('vision','swap'),('impulse','wrong')]:
        if not (folder/(bad+seed+'.json')).exists(): continue
        u,v=[np.array(get(i+seed)) for i in (k,bad)]
        d=u-b
        print(k,'n',u[:,0].sum(),'vs base',ci(d[:,0]),'gain/lost',sum(d[:,0]>0),sum(d[:,0]<0),'vs swap',ci((u-v)[:,0]),'swap n',sum(v[:,0]),'meal',ci(d[:,2]),'harm',ci(d[:,3]),'edits',u[:,4].mean())
for k in ['online','Impulse625000','Impulse626000']:
    y,p,s=np.array(get(k)).T
    print(k,len(p),1-p.mean()/y.mean(),ci(y-p),ci(s-p))
    if k!='online':
        r=np.array(get(k.replace('Impulse','Raw')))
        print('raw minus impulse',ci(r[:,1]-p))
d=get('replica')
print('replica',ci(np.array(d['blind'])-d['randomlocal']))
d=get('held')
m=np.array(d['live'])
v=np.array(d['value'])[m]
pred=np.array(d['score'])[m].argmax(2)
val=np.take_along_axis(v,pred,axis=1)
print('held',ci(val[:,1]-val[:,0]),ci(val[:,1]-val[:,2]))
print('visual',ci(np.diff(-np.array(d['error'])[m,:2],axis=1).ravel()))
