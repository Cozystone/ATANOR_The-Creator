"""Resample entire worlds, keeping all repeated events and alternative actions together."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def load(s):
    with np.load(root/f'rung31_{s}_0.npz') as d:
        r=d['rows'];r[:,0]+=512*s
        return r,d['actual'],d['runner'],d['dr']
def report(group,data):
    r,a,b,dr=data
    world,t,end,prev,pos,same,k=r.T
    assert np.all(a!=b) and np.all(a[t==end]==4) and np.isin(a[t!=end],[2,3]).all()
    print('##',group)
    print()
    print('|stage|window|N|worlds|ties %|agree % [95%]|positive %|negative %|balanced %|all alternatives %|all ties %|')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    w=np.unique(world)
    rng=np.random.default_rng(31917)
    freq=rng.multinomial(len(w),np.full(len(w),1/len(w)),size=4096).astype(float)
    def count(m):return np.bincount(world[m],minlength=1536)[w]
    def pct(v):return f'{100*v.mean():.2f}' if v.size else '-'
    for turn in (False,True):
        mask=(t!=end)==turn
        for H in [1,16,48,96,'end+16']:
            if H=='end+16' and not turn:continue
            h=end-t+16 if isinstance(H,str) else np.full(len(a),H)
            v=dr.astype(float).cumsum(2)[np.arange(len(a)),:,h-1]
            signed=(v[np.arange(len(a)),a,None]-v)*(2*pos[:,None]-1)
            z=signed[np.arange(len(a)),b]
            untied=mask&(abs(z)>1e-6)
            right=z>1e-6
            yes=right[untied&(pos==1)];no=right[untied&(pos==0)]
            balanced=pct(np.array([yes.mean(),no.mean()])) if len(yes) and len(no) else '-'
            ci='-'
            if untied.any():
                den=freq@count(untied);num=freq@count(untied&right)
                lo,hi=np.quantile(num[den>0]/den[den>0],[.025,.975])
                ci=f'[{100*lo:.2f}, {100*hi:.2f}]'
            allpairs=signed[mask[:,None]&(np.arange(9)!=a[:,None])]
            nz=abs(allpairs)>1e-6
            print('','turn' if turn else 'contact',H,mask.sum(),len(np.unique(world[mask])),pct(~untied[mask]),pct(right[untied])+' '+ci,pct(yes),pct(no),balanced,pct(allpairs[nz]>0),pct(~nz), '',sep='|')
    print()
if __name__=='__main__':
    runs=[load(i) for i in range(3)]
    report('pooled',list(map(np.concatenate,zip(*runs))))
    for i,d in enumerate(runs):report(str(i+6),d)

    print('## Delay checks')
    r,a,b,d=map(np.concatenate,zip(*runs))
    i=np.arange(len(a))
    actual=d[i,a].astype(float);alt=d[i,b].astype(float)
    sign=2*r[:,4]-1
    for name,mask in [('contact',r[:,1]==r[:,2]),('turn',r[:,1]!=r[:,2])]:
        gap=((actual-alt)*sign[:,None]).cumsum(1)
        z=gap[:,47]
        area=gap[:,:48].mean(1)
        ok=mask&(abs(area)>1e-6)
        print(f'- {name} 48 mean trajectory agreement {100*(area[ok]>0).mean():.2f}%, N={ok.sum()}, final non-ties {(mask&(abs(z)>1e-6)).sum()}, mean signed final gap {z[mask].mean():.6f}, mean signed area {area[mask].mean():.6f}')
        if name=='contact':
            for val in [-1,1]:
                m=mask&(sign==val)
                for h in [1,4,16]:
                    repeat=(alt[:,1:h+1]*val>.015).any(1)
                    print(f'- contact sign {val}, same-sign event on runner-up branch within next {h}: {100*repeat[m].mean():.2f}% of {m.sum()}')
