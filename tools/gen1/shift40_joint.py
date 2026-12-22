"""Resolve coincident footprints only at fit time. No change to the live organism."""
from shift40_fit import *
import shift40,shift40_general as general
import time
def counterpart(u):
    a=u.cpu().numpy()
    idx=np.lexsort((a[:,1],a[:,0]))
    l,r=idx[:-1],idx[1:]
    ok=(a[l,0]==a[r,0])&(a[l,1]==a[r,1])&(a[l,145]*a[r,145]<0)
    l,r=l[ok],r[ok]
    ok=(a[l,:139]==a[r,:139]).all(1)&(a[l,140]==a[r,140])&(abs(a[l,139]-a[r,139])<1e-5)
    l,r=l[ok],r[ok]
    assert len(np.unique(np.r_[l,r]))==2*len(l)
    j=np.arange(len(a));j[l]=r;j[r]=l
    return torch.as_tensor(j,device=u.device)
def together(u,horizon):
    q=rule.regress(u,horizon)
    other=counterpart(u)
    paired=other!=torch.arange(len(u),device=u.device)
    # Original two rows carry equal weight. Share one outcome fit conditional on relative age.
    j=torch.where(paired&(u[:,145]>0))[0];k=other[j]
    f=u[j,139];size=u[j,140]
    x=torch.stack([torch.ones_like(f),f,f.square(),size.log()],1)
    dt=(u[j,146]-u[k,146])/384
    xx=torch.cat([x,x*dt[:,None]],1)
    b=torch.linalg.lstsq(xx,u[j,138]).solution
    c=b[:4]+dt[:,None]*b[4:]
    a=u[:,137].long()
    out=[]
    for h in range(9):
        valid=(a==h)&(u[:,140]>=2)&(u[:,143]>=2)
        dx=(u[valid,142]-u[valid,139]).median()
        dy=(u[valid,143]/u[valid,140]).log().clamp(-.45,.45).mean()
        z=f+dx*horizon
        out.append(c[:,0]+c[:,1]*z+c[:,2]*z.square()+c[:,3]*(size.log()+dy*horizon))
    v=torch.stack(out,1).masked_fill(q[j]==-100.,-100.)
    v[q[j].eq(0).all(1)]=0
    assert torch.isfinite(v).all()
    q[j]=v;q[k]=v
    print('paired',len(j),b.tolist(),flush=True)
    return q,other,paired
def fitjoint(i):
    net=model('X'+str(i)).net
    tmp=folder40/f'change{i}'
    out=folder40/f'joint{i}.pt'
    src=inspect.getsource(rule.fit).replace('range(1,1501)','range(1,4001)').replace('q=regress(data,1)','q,other,paired=together(data,2)').replace('505)',str(40505+i)+')').replace('vital5_strict.pt',out.name)
    src=src.replace('        z=F.linear','        v2=data[other[i]]\n        dw=dw+paired[i,None,None]*m.write(v2[:,139:142],v2[:,145],v2[:,146])\n        z=F.linear')
    assert 'v2=data' in src and 'vital5_strict.pt' not in src and 'together' in src
    env=dict(vars(rule),birth=lambda:net,cache=tmp,dst=folder40,together=together)
    exec(src,env);env['fit']()
    assert all(torch.isfinite(v).all() for v in torch.load(out,weights_only=True).values())
if __name__=='__main__':
    start=time.monotonic()
    for i in range(5):
        while not (dst/f'shift40_change{i}.npz').exists():
            if time.monotonic()-start>3600:raise TimeoutError(i)
            time.sleep(8)
        t=f'joint{i}'
        fitjoint(i)
        shift40.test(t)
        general.general(t)
