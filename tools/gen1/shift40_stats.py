"""Paired world bootstrap conditional on the five fixed lineages."""
import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'docs/gen1'
w=np.random.default_rng(40111).multinomial(512,np.ones(512)/512,3000)
w=np.vstack((np.ones(512),w))
def fmt(x):
    lo,hi=np.percentile(x[1:],[2.5,97.5])
    return f'{x[0]:.2f} [{lo:.2f},{hi:.2f}]'
def metrics(k,i):
    if k=='home':
        d=np.load(p/'pair34_e25home.npz');g=d['general'];a=np.load(p/'pair34_probehome.npz')['own']
    elif k=='X':
        d=np.load(p/f'cross37_evalX{i}.npz');g=d['general'];a=d['own']
    else:
        d=np.load(p/f'shift40_{k}{i}.npz');a=d['own'];g=np.load(p/f'shift40_reach{k}{i}.npy')
    s=d['seq']
    v=w@np.column_stack([a[:,0:4],s[:,:,1].mean(1),s[:,-1,2],g])
    v[:,7]/=v[:,8]
    v[:,:7]/=512
    return v[:,:8]*[100,100,100,1,100,100,100,100]
def scenes(pattern='shift40_scene*.csv'):
    d=pd.concat([pd.read_csv(z) for z in sorted(p.glob(pattern))])
    print('|past/current|opportunities|repeat|neutral|other or missed|repeat % among pair|')
    print('|---|---|---|---|---|---|')
    for prior,r,name in [(1,0,'food/food'),(1,2,'food/harm'),(0,2,'new/harm')]:
        q=d[(d.prior==prior)&(d.role==r)]
        a=q.answer==q.obj;b=q.answer==q.alt
        def count(x):return w@np.bincount(q.world,x,minlength=512)
        print(f'|{name}|{len(q)}|{a.sum()}|{b.sum()}|{len(q)-a.sum()-b.sum()}|{fmt(100*count(a)/count(a|b))}|')
    u=d[d.prior==1].pivot(index=['line','world','mirror'],columns='role',values=['obj','alt','answer']).dropna()
    ok=(u.answer.eq(u.obj)|u.answer.eq(u.alt)).all(axis=1)
    print('\nCommon choices',int(ok.sum()),'of',len(u),'repeat food and harm',u.answer.eq(u.obj)[ok].sum().tolist())
def report():
    print('|line|first|2-3|within3|wait|seven|alive|general alive|reach|')
    print('|---|'+'---|'*8)
    r={}
    for k in ['home','X','raw','fixed','change','joint']:
        z=[]
        for i in range(1 if k=='home' else 5):
            try:x=metrics(k,i)
            except FileNotFoundError:continue
            z.append(x)
            print('|'+k+str(i)+'|'+'|'.join(f'{v:.2f}' for v in x[0])+'|')
        if z:
            r[k]=np.mean(z,axis=0)
            print('|'+k+' mean|'+'|'.join(f'{v:.2f}' for v in r[k][0])+'|')
    for a,b in [('raw','X'),('change','fixed'),('change','X'),('change','home'),('joint','change'),('joint','X')]:
        if a in r and b in r:print('|'+a+' minus '+b+'|'+'|'.join(map(fmt,(r[a]-r[b]).T))+'|')
if __name__=='__main__':
    report()
    if list(p.glob('shift40_scene*.csv')):
        print();scenes()


    for k in ('change','joint'):
        pattern=f'shift40_retest{k}*.csv'
        if len(list(p.glob(pattern)))==5:
            print('\n##',k);scenes(pattern)
