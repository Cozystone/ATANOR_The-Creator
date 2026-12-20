from due_order import *
rng=np.random.default_rng(319)
def predict(i,t,a,y,online):
    key=np.sort(a[:,:3],axis=1)@np.array([1,10,100])+1000*a[:,3]
    seq=a@np.array([1,10,100,1000])
    if online:
        old=(i[:,None]==i[None,:])&(t[None,:]+32<=t[:,None])
        def group(k):
            return ((k[:,None]==k[None,:])&old)
        def avg(mask,p,n):
            return ((mask*y).sum(1)+p*n)/(mask.sum(1)+n)
        b=avg(group(key),avg(old,.5,2),2)
        return b,avg(group(seq),b,10)
    tr=i<1024
    def avg(k,p,n):
        return (np.bincount(k[tr],y[tr],minlength=10000)[k]+p*n)/(np.bincount(k[tr],minlength=10000)[k]+n)
    b=avg(key,y[tr].mean(),2)
    return b,avg(seq,b,10)
def analyze(mode):
    i,t,v,r=events(load(mode)[0])
    print(mode,len(i),r.any(1).mean())
    ok=v[:,:4,0].all(1)&~r[:,:4].any(1)
    i,t,a,y=i[ok],t[ok],v[ok,:4,1].astype(int),r[ok,4:].any(1)
    for online in (False,True):
        def score(a):
            if not online:return predict(i,t,a,y,False)
            out=np.zeros((2,len(i)))
            for p,q in zip(bounds,bounds[1:]):
                out[:,p:q]=predict(i[p:q],t[p:q],a[p:q],y[p:q],True)
            return out
        bounds=np.r_[0,np.flatnonzero(np.diff(i))+1,len(i)]
        b,p=score(a);sel=i>=1024
        loss=lambda x:(x[sel]-y[sel])**2
        d=loss(p)-loss(b)
        sd=np.bincount(i[sel],d-d.mean(),minlength=2048)
        half=1.96*np.linalg.norm(sd)/len(d)
        print('online',online,len(d),loss(b).mean(),loss(p).mean(),d.mean(),half,'affected',(d!=0).sum(),flush=True)
        vals=[]
        for j in range(100):
            shuffled=a.copy();shuffled[:,:3]=rng.permuted(a[:,:3],axis=1)
            vals.append(loss(score(shuffled)[1]).mean())
        print('shuffle',np.mean(vals),sum(v<=loss(p).mean() for v in vals),flush=True)
for mode in ('fixed','manual'):analyze(mode)
