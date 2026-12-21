"""Lifetime fast recurrent weights learned only from changes in integrity."""
from syn19_eval import *
from torch import nn
import sys
class Fast(nn.Module):
    def __init__(s):
        super().__init__()
        s.key=nn.Linear(128,16)
        s.query=nn.Linear(128,16)
        s.value=nn.Linear(137,16)
        s.out=nn.Linear(16,128,bias=False)
        nn.init.zeros_(s.out.weight)
        s.ret=nn.Parameter(torch.zeros(16))
    def read(s,u,f):
        q=torch.nn.functional.normalize(s.query(u),dim=-1)
        return u+s.out((f@q.unsqueeze(-1)).squeeze(-1)).tanh()
    def write(s,h,a,e,f):
        k=torch.nn.functional.normalize(s.key(h),dim=-1)
        v=s.value(torch.cat([h,a],-1)).tanh()*e.tanh().unsqueeze(-1)
        return torch.lerp(f,v.unsqueeze(-1)*k.unsqueeze(-2),s.ret.sigmoid()[:,None])
class Life:
    def __init__(s,net,n,g,on):
        s.net=net;s.g=g;s.on=on;s.eye=torch.eye(9,device=M.DEV)
        s.h=s.eye.new_zeros(n,128);s.last=s.h[:,:9];s.r=s.h[:,0]
        s.f=s.eye.new_zeros(n,16,16)
    def act(s,x):
        s.x=x
        s.u=s.net.cell(x,s.h)
        s.h=s.g.read(s.u,s.f)
        return M.logits9(s.net,s.h,x).argmax(1)
    def observe(s,a,al,dr):
        s.last=s.eye[a]*al[:,None];s.r=dr*10
        s.e=s.r-s.net.fore(torch.cat([s.h,s.last],1),s.x)[:,480]
        s.f=s.g.write(s.h,s.last,s.e,s.f)
        if s.on=='wrong':s.f=s.f.roll(1,0)
        if s.on=='off':s.f.zero_()
@torch.no_grad()
def batch(net,g,j,check=False):
    w=room(128,22000000+j,'color')
    c=Life(net,128,g,'on')
    b=Bare(net,128,(None,'off'),None)
    rows=[]
    try:
        for t in range(384):
            if t==96 and j%2:change(w,'color',22001000+j)
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone()
            dr,_,_=w.step(a)
            c.observe(a,al,dr)
            if check:
                assert torch.equal(b.act(x),a) and torch.equal(c.h,b.h)
                b.observe(a,al,dr)
            rows.append((x,c.last,c.r,al))
    finally:w.pool.shutdown()
    return [torch.stack(v) for v in zip(*rows)]
def train():
    torch.manual_seed(2200)
    net,_=parent('home12');net.requires_grad_(False)
    g=Fast().to(M.DEV)
    opt=torch.optim.Adam(g.parameters(),lr=.003)
    for j in range(1,301):
        x,a,r,alive=batch(net,g,j,j==1)
        if j==1:print('exact 49152',flush=True)
        h=x.new_zeros(128,128);f=x.new_zeros(128,16,16)
        preds=[];future=torch.zeros_like(r)
        for t in range(382,-1,-1):future[t]=M.R.FADE*(r[t+1]+future[t+1])
        for t in range(384):
            h=g.read(net.cell(x[t],h),f)
            ha=torch.cat([h,a[t]],1)
            preds.append(net.far(ha)[:,0])
            e=r[t]-net.fore(ha,x[t])[:,480]
            f=g.write(h,a[t],e,f)
        loss=((torch.stack(preds)-future).square()*alive).sum()/alive.sum()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(g.parameters(),1.,error_if_nonfinite=True);opt.step()
        if j%10==0 or j==1:
            print(j,loss.item(),g.out.weight.norm().item(),flush=True)
            torch.save(dict(g=g.state_dict(),j=j,opt=opt.state_dict()),cache/'key22.pt')
    torch.save(g.state_dict(),dst/'key22.pt')
if __name__=='__main__':train()
