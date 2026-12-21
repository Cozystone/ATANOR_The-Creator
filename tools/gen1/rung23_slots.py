"""E23 port of DaySlotBeing, used only in experimental copies."""
from rung23_diag import port,scene_log
from rung23 import *
from rear2 import Core
from joint4_data import anchor,desc
import torch.nn.functional as F
class Slots(Real):
    def __init__(s,net,n,g,on='on'):
        super().__init__(net,n,g,'on')
        s.mode=on
        s.slow=port(net)
        s.S=s.h.new_zeros(n,16,4)
        s.RC=s.h.new_zeros(n,4,96)
        s.ages=s.h.new_zeros(n,4)
        s.ta=s.h.new_zeros(n,2,16)
        s.search=torch.ones(n,device=s.h.device,dtype=torch.bool)
        s.src=torch.full((n,),-1,device=s.h.device,dtype=torch.long)
        s.tick=0;s.i=torch.arange(n,device=M.DEV)
        # Existing GRU candidate input weights restricted to the two central columns.
        w=net.cell.weight_ih.detach()[-128:,:480].clone().view(128,3,10,16)
        s.centre=s.slow.basis@w[:,:,:,7:9].flatten(1)
        s.reader=None
    def night(s):
        keep=s.ta.abs().sum((1,2))>0
        tgt=torch.where(s.src>=0,s.src,s.ages.argmax(1))
        mask=F.one_hot(tgt,4).bool()&keep[:,None]
        content=torch.cat([s.ta.flatten(1),s.S.flatten(1)],1)
        s.RC=torch.where(mask[:,:,None],content[:,None],s.RC)
        s.ages=((s.ages+1)*(~mask)).clamp_max(65535)
        if s.mode=='empty':s.RC.zero_()
        s.S=torch.zeros_like(s.S);s.ta=torch.zeros_like(s.ta)
        s.src.fill_(-1);s.search.fill_(True)
    def act(s,x):
        # No role-change information. Offset from 96-step probes.
        if s.tick%96==48:s.night()
        s.q=F.linear(x[:,:480].view(-1,3,10,16)[:,:,:,7:9].flatten(1),s.centre).tanh()
        k=s.RC[:,:,:32].reshape(-1,4,2,16)
        sim=(F.normalize(k,dim=3)*F.normalize(s.q)[:,None,None]).sum(-1)
        v,j=sim.amax(2).max(1)
        s.fire=s.search&(v>.98)
        row=s.RC[s.i,j]
        s.S=torch.where(s.fire[:,None,None],row[:,32:].view(-1,16,4),s.S)
        s.ta=torch.where(s.fire[:,None,None],row[:,:32].view(-1,2,16),s.ta)
        s.src=torch.where(s.fire,j,s.src);s.search=s.search&~s.fire
        s.token,s.valid=anchor(x)
        s.p=s.genes.origin+sum(s.genes.write(desc(x,s.keys[:,i]),s.val[:,i],s.age[:,i]) for i in range(2))+s.trace
        s.retrieved=s.S.roll(1,0) if s.mode=='other' else s.S
        if s.reader is not None and s.mode!='off':
            s.p=s.p+s.reader(s.q,s.retrieved)
        return Core.act(s,x)
    def observe(s,a,al,dr):
        super().observe(a,al,dr)
        use=s.last if s.mode!='nohand' else al[:,None].expand(-1,9).float()
        fed=(s.r>0)&(use[:,4]>0)
        same=F.cosine_similarity(s.q,s.ta[:,0])>.9
        s.ta=torch.where(fed[:,None,None],torch.stack([s.q,torch.where(same[:,None],s.ta[:,1],s.ta[:,0])],1),s.ta)
        s.search=s.search&~fed
        s.S=s.slow.write(s.S,s.q,use,s.r)
        s.tick+=1
@torch.no_grad()
def check():
    net,g=parent('home12');w=room(128,23009000,'color')
    b=Real(net,128,g,'on');c=Slots(net,128,g)
    calls=0;writes=0
    for t in range(384):
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        a=c.act(x);u=b.act(x)
        assert torch.equal(a,u) and torch.equal(b.h,c.h) and torch.equal(b.p,c.p)
        al=w.alive.clone()
        calls+=int((al&c.fire).sum())
        if t%96==48:writes+=int((c.ages==0).sum())
        dr,_,_=w.step(a);c.observe(a,al,dr);b.observe(a,al,dr)
    w.pool.shutdown()
    report=dict(exact=128*384,writes=writes,calls=calls)
    print(report);(dst/'rung23_slots_zero.json').write_text(json.dumps(report))
if __name__=='__main__':check()
