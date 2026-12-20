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
def run(branch="fork"):
    l,x,y=load('fixed');f,xx,yy=load(branch)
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
    for sel in (gap<32,(gap>=32)&(gap<128),gap>=128):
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
    print("different actions and endings", (l[:,128,1]!=f[:,128,1]).sum(),(d!=0).sum())
def confirm(strong=False):
    rows={}
    start=9960500 if strong else 9960400
    arms=['off_0.0','loop_4.0','loopflat_4.0'] if strong else ['off_0.0','loop_1.0','loopflat_1.0','loopcontrol_1.0']
    for m in arms:
        def cat(key):
            return np.concatenate([np.load(root/f'omit_{j}_{m}.npz')[key] for j in range(start,start+4)])
        y=cat('y');l=cat('log')
        al,a,st,r,meals,harms=l.transpose(2,0,1)
        hungry=((np.diff(meals,prepend=0,axis=1)>0)&(st<.3)).sum(1)
        distinct=sum(((a==k)&(al>0)).any(1).astype(int) for k in range(9))
        rows[m]=y[:,0]
        print(m,y.sum(0),hungry.sum(),distinct.mean())
        if m.startswith('off'):base=a;orig=al
        else:
            div=(a!=base)&(orig>0)&(al>0)
            t=div.argmax(1)
            first=a[np.arange(len(t)),t]
            novel=~((a==first[:,None])&(np.arange(384)<t[:,None])).any(1)
            print('diverge, unseen at divergence',div.any(1).sum(),(novel&div.any(1)).sum())
            for sel in (novel&div.any(1),~novel&div.any(1)):
                print("descriptive paired delta",sel.sum(),ci((y[:,0]-rows[arms[0]])[sel]) if sel.sum()>1 else "insufficient")
    print("flat-off",ci(rows[arms[2]]-rows[arms[0]]))
    for m,v in rows.items():
        d=rows[arms[1]]-v
        if strong:print("97.5%",d.mean()+np.array([-1,1])*2.2414*d.std(ddof=1)/len(d)**.5)
        print('loop minus',m,ci(d),(d>0).sum(),(d<0).sum())
if __name__=='__main__':
    import sys
    if 'confirm' in sys.argv:confirm('strong' in sys.argv)
    else:run('one' if 'one' in sys.argv else 'fork')

