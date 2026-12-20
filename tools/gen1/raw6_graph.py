"""Infer a smooth basis from anonymous co-occurrence. No pixel order."""
import raw6,inspect
from raw6 import *
def embed(g,x):
    f=(x*(g['rel']>.05))
    c=F.normalize(f,dim=0)
    A=(c.T@c).clamp_min(0).pow(3)
    A.fill_diagonal_(0)
    s=A.sum(1).clamp_min(.1).rsqrt()
    ev,U=torch.linalg.eigh(s[:,None]*A*s[None])
    gain=U[:,-1].abs()*s
    keep=gain>gain.max()*.5
    idx=keep.nonzero().flatten()
    g['rel']=g['rel']*keep
    B=A[keep][:,keep]
    t=B.sum(1).clamp_min(.01).rsqrt()
    _,v=torch.linalg.eigh(B*t[:,None]*t[None])
    rank=(v[:,-2]*t).argsort().argsort().float()
    g['axis']=torch.zeros_like(s)
    g['axis'][idx]=(rank/(len(idx)-1)-.5)*1.3
    g['pc']=gain/gain.max()*keep
    print('active',len(idx),'eigenvalues',ev[-6:])
    return keep
def build():
    src=inspect.getsource(raw6.learn)
    src=src[:src.index('    gram=')]+'''    keep=embed(g,x)
    x=x*keep;y=y*keep
    valid=x.any(1)
    u=u[valid];a=a[valid];r=r[valid];x=x[valid];y=y[valid]
'''+src[src.index('    d=project'):]
    src=src.replace('v[:,0].median()','v[:,0].mean()').replace('range(900)','range(300)').replace("f'{span}.pt'","f'd{span}.pt'")
    ns=dict(vars(raw6),embed=embed)
    exec(src,ns);ns['learn']()
if __name__=='__main__':build()
