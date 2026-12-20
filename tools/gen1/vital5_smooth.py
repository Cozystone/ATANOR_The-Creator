"""Low variance return estimate. No sign constraints on coefficients."""
from vital5 import *
import vital5,inspect
def regress(u,horizon):
    a=u[:,137].long();r=u[:,138];f=u[:,139];size=u[:,140]
    n=torch.bincount(a,minlength=9)
    quick=torch.bincount(a,(r.abs()>.15).float(),minlength=9)/n>.01
    support=(n>.05*len(u))&~quick
    x=torch.stack([torch.ones_like(f),f,f.square(),size.log()],1)
    b=torch.stack([torch.linalg.lstsq(x[k],r[k]).solution for k in (u[:,145]>0,u[:,145]<0)])
    print('whole regression',b,flush=True)
    c=b[(u[:,145]<0).long()]
    q=[]
    for i in range(9):
        valid=(a==i)&(size>=2)&(u[:,143]>=2)
        dx=(u[valid,142]-f[valid]).median()
        dy=(u[valid,143]/size[valid]).log().clamp(-.45,.45).mean()
        z=f+dx*horizon
        q.append(c[:,0]+c[:,1]*z+c[:,2]*z.square()+c[:,3]*(size.log()+dy*horizon))
    q=torch.stack(q,1).masked_fill(~support,-100.)
    q[quick[a]]=0
    return q
if __name__=='__main__':
    src=inspect.getsource(vital5.train).replace('(2,5)','(1,3,6)').replace('(750,1500)','(1500,)')
    ns=dict(vars(vital5),estimate=regress)
    exec(src,ns);ns['train']()
