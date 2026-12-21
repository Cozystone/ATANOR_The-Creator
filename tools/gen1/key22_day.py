"""OG-days-1 slow write, zero read, no optimizer or world flag."""
from key22 import *
class Slow(nn.Module):
    def __init__(self,net):
        super().__init__()
        # Fixed low-rank coordinates of the body's existing input-to-head matrix.
        _,_,v=torch.linalg.svd(net.far[0].weight[:,:128].detach().cpu(),full_matrices=False)
        self.register_buffer('basis',v[:16].clone())
        self.wv2=nn.Linear(1,4).requires_grad_(False)
        self.register_buffer('slow_keep',torch.tensor(6.))
        self.register_buffer('slow_rate',torch.tensor(-1.))
        self.read=nn.Linear(4,128,bias=False)
        nn.init.zeros_(self.read.weight)
    def key(self,h):
        return torch.tanh(h@self.basis.T)
    def write(self,S,kp,last,felt):
        used=last[:,4:5,None]
        return self.slow_keep.sigmoid()*S+self.slow_rate.sigmoid()*used*kp[:,:,None]*self.wv2(felt[:,None]).tanh()[:,None,:]
    def forward(self,h,S):
        return h+self.read(torch.bmm(self.key(h)[:,None],S).squeeze(1))
@torch.no_grad()
def verify_zero():
    net,g=parent('home12')
    torch.manual_seed(22871)
    p=Slow(net).to(M.DEV)
    w=room(128,22871000,'color')
    base=Real(net,128,g,'on')
    b=Real(net,128,g,'on')
    S=b.h.new_zeros(128,16,4)
    used=0
    def hook(module,inputs,h):return p(h,S)
    try:
        for t in range(384):
            x=M.sense9(w.picture(),b.r,w.store,b.last,w.body())
            a=base.act(x)
            handle=net.cell.register_forward_hook(hook)
            try:z=b.act(x)
            finally:handle.remove()
            assert torch.equal(a,z) and torch.equal(base.h,b.h) and torch.equal(base.p,b.p)
            al=w.alive.clone()
            dr,_,_=w.step(a)
            for c in (base,b):c.observe(a,al,dr)
            S=p.write(S,p.key(b.h),b.last,b.r)
            used+=int(b.last[:,4].sum())
    finally:w.pool.shutdown()
    assert S.isfinite().all() and S.abs().max()>0
    result=dict(checks=128*384,writes=used,max_abs=float(S.abs().max()),nonzero=int(S.abs().sum((1,2)).gt(0).sum()),trainable=[k for k,v in p.named_parameters() if v.requires_grad])
    print(result)
    (dst/'key22_zero.json').write_text(json.dumps(result))
    torch.save(p.state_dict(),dst/'key22_zero.pt')
if __name__=='__main__':verify_zero()
