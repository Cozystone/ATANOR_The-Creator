"""Offline only. Object index and contact flags never enter an agent."""
from rung26 import *
from rung23_diag import feat,fit,predict
@torch.no_grad()
def run(b):
    v=torch.load(cache/f'rung24base{b}.pt',map_location='cpu',weights_only=True)
    net,g=parent('home12');slow=Slots(net,512,g).slow.cpu()
    t,i=torch.where(v[:,:,-3]>0)
    x=v[t,i];q=x[:,:16];obj=x[:,-2].long()
    assert (x[:,-4]==1).all() and (x[:,-7]==4).all()
    delta=slow.write(torch.zeros(len(x),16,4),q,F.one_hot(x[:,-7].long(),9),10*x[:,-1])
    keep=float(slow.slow_keep.sigmoid())
    hist=[[] for _ in range(512)];rows=[];prev=[];mem=[];first=[]
    for j,k in enumerate(i.tolist()):
        h=hist[k];same=[u for u in h if obj[u]==obj[j]]
        assert bool(same)==bool(x[j,-5])
        if same:
            rows.append(j);prev.append(same[-1])
            recent=h[-4:]
            u=recent[int(F.cosine_similarity(q[j],q[recent]).argmax())]
            def mix(a):return (delta[a]*(keep**(t[j]-t[a]-1))[:,None,None]).sum(0)
            mem.append(torch.stack([mix(h),mix(same),mix([same[-1]]),mix([u])]))
        else:first.append(j)
        h.append(j)
    y=x[prev,-1]>0;ids=i[rows];Q=q[rows]
    scores=[]
    for S in [None,x[rows,16:80].reshape(-1,16,4),*torch.stack(mem).unbind(1)]:
        X=Q if S is None else feat(Q,S)
        a=torch.zeros_like(y)
        for f in range(4):
            m=ids%4==f
            a[m]=predict(X[m],fit(X[~m],y[~m]))>0
        scores.append((y==a).float())
    counts=torch.stack([torch.bincount(ids,minlength=512),torch.bincount(ids[~y],minlength=512)],1)
    # Paired intervention: remove only large events from other objects before first night.
    f=[j for j in first if t[j]<48]
    S=x[f,16:80].view(-1,16,4);sub=torch.zeros_like(S)
    for l,j in enumerate(f):
        a=[u for u in hist[i[j]] if u<j]
        if a:sub[l]=mix(a)
    d={}
    for s in (6,7):
        r=base(s,'old',net);w=net.far[2].weight[:,:,None]
        n=x[f,80:89].to(M.DEV);z=x[f,89:665].to(M.DEV).view(-1,64,9)
        for name,cut in [('D',thresh(s)),('E',threshold(s))]:
            def cancel(A):
                p=r(q[f].to(M.DEV),A.to(M.DEV))
                return ((score(n,z+p*(n.std(1)>cut)[:,None,None],w).argmax(1)!=4)).cpu()
            before=cancel(S);after=cancel(S-sub)
            d[name+str(s)]=[[int((a&(x[f,-1]>0 if good else x[f,-1]<0)).sum()) for a in [before,before&~after,~before&after]] for good in [True,False]]
    print(b,len(f),d,flush=True)
    out=torch.stack(scores,1)
    print(len(y),int((~y).sum()),out.mean(0),.5*(out[y].mean(0)+out[~y].mean(0)),flush=True)
    mat=torch.zeros(512,6).index_add_(0,ids,out)
    return counts.numpy(),mat.numpy(),d,len(f)
if __name__=='__main__':
    torch.set_num_threads(3)
    data=[run(b) for b in (0,1)]
    w=np.random.default_rng(26001).multinomial(512,np.ones(512)/512,4000)
    w=np.vstack([np.ones(512),w])
    def ci(x):return np.stack([x[0],*np.quantile(x[1:],[.025,.975],axis=0)]).round(5).tolist()
    result=[];tot=[]
    for c,m,d,n in data:
        a=w@c;acc=(w@m)/a[:,:1];tot.append(np.column_stack([a,a[:,1]/a[:,0]]))
        result.append(dict(events=ci(tot[-1]),accuracy=ci(acc),split_minus_mix=ci(acc[:,3]-acc[:,2]),first48=n,cancel=d))
    result.append(dict(block_minus_on=ci(tot[1]-tot[0])))
    (dst/'rung26_probe.json').write_text(json.dumps(result,indent=1))
