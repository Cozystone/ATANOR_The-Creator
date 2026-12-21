from pulse18 import origin
from resume601 import *
from freq15 import Triple
from torch.utils.checkpoint import checkpoint
import inspect,sys
folder=cache/'syn19'
folder.mkdir(exist_ok=True)
class Plastic(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.alpha=torch.nn.Parameter(torch.zeros(128,128))
        s.gate=torch.nn.Linear(1,2)
    def step(s,cell,x,h,tr,shuffle=False):
        new=cell(x,h)
        i=torch.nn.functional.linear(x,cell.weight_ih,cell.bias_ih).chunk(3,1)
        j=torch.nn.functional.linear(h,cell.weight_hh,cell.bias_hh).chunk(3,1)
        r,z=(i[0]+j[0]).sigmoid(),(i[1]+j[1]).sigmoid()
        u=i[2]+r*j[2]
        change=torch.bmm(s.alpha*tr,h.unsqueeze(2)).squeeze(2)
        new=new+(1-z)*((u+r*change).tanh()-u.tanh())
        f=x[:,480:481]
        decay,mod=s.gate(f.roll(1,0) if shuffle else f).unbind(1)
        tr=torch.lerp(tr,new[:,:,None]*h[:,None,:]*mod.tanh()[:,None,None],decay.sigmoid()[:,None,None])
        return new,tr

def replay(net,p,X):
    def block(h,tr,xs):
        ys=[]
        for x in xs:
            h,tr=p.step(net.cell,x,h,tr)
            ys.append(h)
        return torch.stack(ys),tr
    h=X.new_zeros(len(X[0]),128)
    tr=X.new_zeros(len(h),128,128)
    chunks=[]
    for xs in X.split(24):
        ys,tr=checkpoint(block,h,tr,xs,use_reentrant=False,preserve_rng_state=False)
        chunks.append(ys);h=ys[-1]
    return torch.cat(chunks)

def grow(net,opt,D,p,po,arm,capture=None):
    if arm=='c':return M.grow_step(net,opt,D)
    def before(loss,far,H):
        po.zero_grad()
        extra=torch.autograd.grad(far(H),tuple(p.parameters()),retain_graph=True) if arm=='b' else None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if capture is not None:capture.update({k:v.grad.clone() for k,v in net.named_parameters() if v.grad is not None})
        if extra:
            for v,d in zip(p.parameters(),extra):v.grad.add_(d)
        po.step()
    src=inspect.getsource(M.grow_step)
    src=src[:src.index('    h = torch.zeros')]+'''    H=torch.cat([replay(net,p,X),F.one_hot(A,A9).float()*al[:,:,None]],2)
    '''+src[src.index('P = net.fore(H[:-1]'):]
    src=src.replace('loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.)','before(loss,far,H)')
    env=dict(vars(M),p=p,before=before,replay=replay)
    exec(src,env)
    return env['grow_step'](net,opt,D)

@torch.no_grad()
def live(net,p,w):
    tr=w.store.new_zeros(w.n,128,128)
    def mod(cell,args,y):
        nonlocal tr
        h,tr=p.step(raw,*args,tr)
        return h
    raw=lambda x,h:torch._VF.gru_cell(x,h,net.cell.weight_ih,net.cell.weight_hh,net.cell.bias_ih,net.cell.bias_hh)
    for key in ('weight_ih','weight_hh','bias_ih','bias_hh'):setattr(raw,key,getattr(net.cell,key))
    handle=net.cell.register_forward_hook(mod) if p else None
    try:return M.live(net,w,sample=0.)
    finally:
        if handle:handle.remove()
        w.pool.shutdown()

def init():
    net,opt,g=origin()
    torch.manual_seed(191)
    p=Plastic().to(M.DEV)
    return net,opt,p,torch.optim.Adam(p.parameters(),lr=opt.param_groups[0]['lr'])
def audit():
    n,o,p,u=init()
    D=live(n,p,Triple(128,150601))
    ref=live(n,None,Triple(128,150601))
    assert all(torch.equal(D[k],ref[k]) for k in D)
    captures=[]
    for arm in 'ab':
        n,o,p,u=init()
        with torch.no_grad():p.alpha.normal_(0,.001)
        c={}
        grow(n,o,D,p,u,arm,c)
        captures.append((c,{k:v.clone() for k,v in n.state_dict().items()},p.alpha.grad.clone()))
    a,b=captures
    diff=[max((a[i][k]-b[i][k]).abs().max().item() for k in a[i]) for i in (0,1)]
    extra=(a[2]-b[2]).norm().item()
    print(diff,extra,torch.cuda.max_memory_allocated(),flush=True)
    assert diff==[0.,0.] and extra>0 and np.isfinite(extra)
    (dst/'syn19_audit.json').write_text(json.dumps(dict(original=diff,alpha=extra,grad=list(a[0]),zero_equal=True)))
if __name__=='__main__':audit()
