import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def get(m):
    data=[np.load(root/f'arbit_{k}_{m}.npz') for k in range(9960100,9960104)]
    return [np.concatenate([a[k] for a in data]) for k in ('z','t','x')]
def ci(d):
    if len(d)<2:return None
    return np.round(d.mean()+np.array([0,-1,1])*2.2414*d.std(ddof=1)/len(d)**.5,5)
z,t,f=get('normal')
i=np.flatnonzero(t<384);u=t[i]
tr=i<1024;te=~tr
ch=z[i,u,7]>0
assert np.all(ch|(z[i,u,0]==z[i,u,8]))
def sparse(a):
    times=[]
    for k in np.flatnonzero(a):
        if not times or k>=times[-1]+32:times.append(k)
    return np.array(times,int)
for name,v in [('visible',z[:,:,5]>0),('conflict',z[:,:,6]>0),('overrule',(z[:,:,6]*z[:,:,7])>0)]:
    for count in (v.sum(1),(v&~np.pad(v[:,:-1],((0,0),(1,0)))).sum(1),np.array([len(sparse(a)) for a in v])):
        print(name,round(count.mean(),3),np.percentile(count,[25,50,75]),(count==0).sum())
selfpick=ch.copy();used=np.zeros(len(i),bool);both=used.copy()
for j,n in enumerate(i):
    k=sparse(z[n,:max(t[n]-31,0),6])
    past=z[n,k,7]>0
    if len(k) and past.any() and not past.all():
        both[j]=True
        success=(z[n,k[:,None]+np.arange(32),4]>0).any(1)
        def rate(b):return (success[b].sum()+1)/(b.sum()+2)
        diff=rate(past)-rate(~past)
        if diff!=0: selfpick[j]=diff>0;used[j]=True
print('eligible train test chose both(test) used changed',tr.sum(),te.sum(),ch.sum(),both[te].sum(),used[te].sum(),(selfpick[te]!=ch[te]).sum())
x=f[i].astype(float)
x=(x-x[tr].mean(0))/x[tr].std(0).clip(.001)
def out(mode):
    b,t2,f2=get(mode)
    assert np.array_equal(t,t2) and np.array_equal(f,f2)
    return b[i[:,None],u[:,None]+np.arange(32),1:3].max(1).astype(float)
normal=out('normal');other=out('other');habit=out('habit');manual=out('manual')
for name,H,E in [('first',np.where(ch[:,None],other,normal),np.where(ch[:,None],normal,other)),('course',habit,normal)]:
    print(name,'habit vs experience vs normal vs manual',*[a.mean(0) for a in (H,E,normal,manual)])
    d=(E-H)[:,0]
    low=f[i,-4]<.3;small=f[i,-2]<=np.median(f[i[tr],-2])
    for key,sel in [('all',i>=0),('overrule',ch),('stay',~ch),('low',low),('high',~low),('small',small),('large',~small)]:
        print(key,sel.sum(),(d[sel]>0).sum(),(d[sel]<0).sum(),ci(d[sel]))
    oracle=np.maximum(H,E)[:,0]
    print('oracle',oracle.mean(),ci(oracle-manual[:,0]),'vs normal',ci(oracle-normal[:,0]))
    mu=d[tr].mean()
    pred=mu+x[te]@np.linalg.solve(x[tr].T@x[tr]+500*np.eye(x.shape[1]),x[tr].T@(d[tr]-mu))
    for label,p in [('always',np.ones(te.sum(),bool)),('native',ch[te]),('own',selfpick[te]),('external',pred>0)]:
        print(label,p.sum(),(H[te,0]+d[te]*p).mean(),ci(d[te]*p),ci(d[te]*(p.astype(float)-1)),ci(d[te]*(p.astype(float)-ch[te])))
u=np.maximum.reduce([normal,other,habit])[:,0]
m=manual[:,0]
print('posthoc union, manual-only, union-only, delta',u.sum(),(m>u).sum(),(u>m).sum(),ci(u-m))
