from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def load(m,start=9960100,num=4):
    def get(seed):
        with np.load(root/f'omit_{seed}_{m}.npz') as z:return [z[k] for k in ('log','x','y')]
    return [np.concatenate(k) for k in zip(*(get(seed) for seed in range(start,start+num)))]
def ci(x):
    x=np.asarray(x,dtype=float);q=x.std(ddof=1)*1.96/len(x)**.5
    return np.round([x.mean(),x.mean()-q,x.mean()+q],5)
def rates(l):
    al,a,st,r,d,c=l[:,:,:6].transpose(2,0,1)
    assert l.shape[1]==384
    out=[]
    for obj in range(3):
        seen=(l[:,:,6+obj]>=16)&(al>0)
        seen[:,:32]=False
        age=np.full(len(l),9);op=np.zeros_like(seen)
        for t in range(353):
            op[:,t]=seen[:,t]&(age>=8)&(d[:,t]!=obj)
            age=np.where(c[:,t]==obj,9,np.where(seen[:,t],0,age+1))
        i,t=np.where(op)
        win=t[:,None]+np.arange(32)
        reached=((al[i[:,None],win]>0)&(d[i[:,None],win]==obj)).any(1)
        hit=(c[i[:,None],win]==obj).any(1)
        out.append(np.stack([st[i,t]<.3,reached,hit],1))
    for v in [np.concatenate(out),out[0]]:
        for z in [v,v[v[:,0]]]:print(len(z),np.round(z[:,1:].mean(0),4),end=' / ')
    print('hungry meals',((c==0)&(st<.3)).sum())
def run():
    l,x,y=load('fixed');f,xx,yy=load('fork')
    assert np.array_equal(l[:,:128],f[:,:128]) and np.array_equal(x,xx)
    for name in ['base','fixed','manual']:
        a,b,c=load(name)
        print(name,c[:,0].sum());rates(a)
    r=l[:,:128,3];positive=r>0
    gap=128-np.where(positive,np.arange(128)+1,0).max(1)
    hist=np.stack([gap,positive.sum(1),*(positive[:,-k:].sum(1) for k in [8,16,32,64,96])],1)
    meals=(l[:,128:224,5]==0).sum(1)
    extra=(f[:,128:224,5]==0).sum(1)-meals
    d=yy[:,0]-y[:,0]
    print('switch delta',ci(d))
    for sel in (gap<32,(gap>=32)&(gap<96),gap>=96):
        print(sel.sum(),meals[sel].mean(),ci(extra[sel]),ci(d[sel]))
    for label,v in [('current',x),('plus',np.c_[x,hist])]:
        v=v.astype(float);tr=v[:1024];z=(v-tr.mean(0))/tr.std(0).clip(.001)
        target=np.stack([meals,extra,d],1)
        mu=target[:1024].mean(0)
        p=mu+z[1024:]@np.linalg.solve(z[:1024].T@z[:1024]+500*np.eye(z.shape[1]),z[:1024].T@(target[:1024]-mu))
        err=(p-target[1024:])**2
        print(label,err.mean(0),'switch if positive',ci(d[1024:]*(p[:,2]>0)), 'always switch',ci(d[1024:]))
        if label=='plus':print('MSE differences',*[ci(v) for v in (err-prev).T])
        prev=err
if __name__=='__main__':run()
