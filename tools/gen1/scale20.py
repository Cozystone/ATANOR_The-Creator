from syn19 import *
from syn19_eval import Real,parent
import syn19_train as old,types
folder=cache/'scale20'
folder.mkdir(exist_ok=True)
class Bound(Plastic):
    mode='on'
    monitor=None
    def read(s,h,tr):
        other=tr.roll(1,0) if s.mode=='wrong' else tr
        weights=s.alpha*other
        mass=weights.abs().sum(2,keepdim=True)
        gain=.1/mass.clamp_min(.1) if s.limit else 1.
        used=weights*gain
        x=torch.bmm(used,h.unsqueeze(2)).squeeze(2)
        if s.monitor is not None:
            s.monitor.append(torch.stack([mass.mean(),(mass>.1).float().mean(),used.abs().sum(2).max(),x.abs().mean(),tr.abs().mean()]))
        return x
    exec(inspect.getsource(Plastic.step).strip().replace('torch.bmm(s.alpha*tr,h.unsqueeze(2)).squeeze(2)','s.read(h,tr)').replace('\n        ','\n    '))
def initial(arm):
    net,opt,p,po=init()
    p.__class__=Bound
    p.limit=arm=='s'
    return net,opt,p,po
class Agent(Real):
    def __init__(s,net,n,genes,on):
        g,s.pl=genes
        super().__init__(net,n,g,on)
        s.slow=s.h.new_zeros(n,128,128) if s.pl else None
    def act(s,x):
        if not s.pl:return super().act(x)
        cell=s.net.cell
        def raw(x,h):return torch._VF.gru_cell(x,h,cell.weight_ih,cell.weight_hh,cell.bias_ih,cell.bias_hh)
        for key in ('weight_ih','weight_hh','bias_ih','bias_hh'):setattr(raw,key,getattr(cell,key))
        def hook(m,args,y):
            h,s.slow=s.pl.step(raw,*args,s.slow)
            return h
        handle=cell.register_forward_hook(hook)
        try:return super().act(x)
        finally:handle.remove()
@torch.no_grad()
def lives(net,p,w):
    c=Agent(net,w.n,(genes,p),'on')
    rows=[]
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone()
            dr,_,_=w.step(a);c.observe(a,al,dr)
            rows.append((x,a,c.r,al))
    finally:w.pool.shutdown()
    return dict(zip(['X','A','F','AL'],[torch.stack(v) for v in zip(*rows)]))
if __name__=='__main__':
    arm=sys.argv[1]
    assert arm in ['c','a','s']
    genes=parent('home12')[1]
    src=inspect.getsource(old.run).replace('syn19_','scale20_').replace('init()','initial(arm)').replace('live(','lives(').replace('chosen=k-50','savepoint(k);chosen=k-50')
    exec(src.replace('scale20_audit','syn19_audit'))
    run(arm)

