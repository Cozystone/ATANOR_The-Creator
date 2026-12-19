"""Read-only oracle. Same lives, independent actions or repeated motor bouts."""
from restore import *
@torch.no_grad()
def probe(hold):
    d=M.DEV
    net=list(models())[0][2]
    n=192
    w=World(n,622017)
    g=torch.Generator(device=d).manual_seed(622018)
    acts=torch.randint(9,(384,n),generator=g,device=d).repeat_interleave(hold,0)
    trace=[]
    M.roll(net,w,act=lambda t,*_:acts[t],beat=lambda b:trace.append((b.x,b.al,b.h)))
    w.pool.shutdown()
    X,al,H=[torch.stack(y) for y in zip(*trace)]
    scale=net.var()[:480].sqrt()
    idx=al[1:]&(torch.arange(383,device=d)[:,None]>=32)
    i,j=torch.where(idx)
    a=acts[i,j]
    tr=j<128
    te=~tr
    x=X[i,j,:480]/scale
    y=X[i+1,j,:480]/scale-x
    outx={}
    def mse(u):
        e=(u-y[te]).square().mean(1)
        return [e[j[te]==k].mean().item() for k in range(128,n)]
    def fit(design,target,train):
        z=design[train].double()
        b=z.T@target[train].double()
        r=z.T@z
        r.diagonal().add_(len(z)*.01)
        return torch.linalg.solve(r,b).float()
    outx['copy']=mse(0)
    outx['no_action']=mse(x[te]@fit(x,y,tr))
    for label,aa in [('action',a),('wrong',acts[i,(j+1)%128])]:
        # wrong labels on training rows only, evaluation uses true actions
        p=torch.zeros_like(y[te])
        for k in range(9):
            m=a[te]==k
            p[m]=x[te][m]@fit(x,y,tr&(aa==k))
        outx[label]=mse(p)
    for name,_,model in models():
        h=torch.zeros(n,128,device=d)
        hs=[]
        for t in range(len(X)):
            h=model.cell(X[t],h)
            hs.append(h)
        ha=torch.cat([torch.stack(hs)[i[te],j[te]],F.one_hot(a[te],9).float()],1)
        outx[name]=mse(model.fore(ha,X[i[te],j[te]])[:,:480]/scale-x[te])
    print(hold,{k:np.mean(v).item() for k,v in outx.items()},flush=True)
    return outx
if __name__=='__main__': record('probe.json',[probe(k) for k in (1,5)])
