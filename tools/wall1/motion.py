"""Per-life local movement learning. No sharing of state across lives."""
from controls import *
class Motion:
    def __init__(self,net,n,mode):
        self.net,self.n,self.mode=net,n,mode
        self.i=torch.arange(n,device=M.DEV)
        self.k=torch.eye(9,device=M.DEV).repeat(n,9,1,1)*.01
        self.r=torch.zeros(n,9,9,1,device=M.DEV)
        self.coef=torch.zeros(n,9,9,device=M.DEV)
        self.scale=net.var()[:480].sqrt()
        self.old=None
    def observe(self,x):
        q=x[:,:480]/self.scale
        if self.old is not None:
            z,p,a=self.old
            key=(self.i,a)
            self.k[key]+=p.transpose(1,2)@p/480
            self.r[key]+=p.transpose(1,2)@(q-z).unsqueeze(2)/480
            self.coef[key]=torch.linalg.solve_ex(self.k[key],self.r[key])[0][:,:,0]
        y=F.pad(q.reshape(-1,3,10,16),(1,1,1,1),mode='replicate')
        patch=y.unfold(2,3,1).unfold(3,3,1).reshape(self.n,480,9)
        self.cur=q,patch
        return (self.coef@patch.transpose(1,2))*self.scale
    def decide(self,t,lg,x,h,delta):
        # Same previous act, body and hidden state for every branch: isolate vision.
        net=self.net
        y=x[:,None].expand(-1,9,-1).clone()
        y[:,:,:480]=(y[:,:,:480]+delta).clamp(0,1)
        y[:,:,M.R.FELT]=0
        y[:,:,M.LAST]=0
        y=y.flatten(0,1)
        f=net.cell(y,h.repeat_interleave(9,0))
        value=M.logits9(net,f,y).max(1).values.view(self.n,9)
        if self.mode=='swap': value=value.roll(1,1)
        adv=value-value.mean(1,keepdim=True)
        return (lg+adv.clamp(-.12,.12)).argmax(1)
    def __call__(self,t,lg,x,h):
        if t<W.DARK:return lg.argmax(1)
        delta=self.observe(x)
        a=self.decide(t,lg,x,h,delta)
        self.old=(*self.cur,a)
        return a

@torch.no_grad()
def test():
    net=next(models())[2]
    rows=[]
    for T in (60,110,160):
        W.L=T+2
        ys=[]
        for a in range(5):
            w=World(64,625000+T)
            def act(t,lg,x,h):
                if t==T:
                    if not a: states.append((x,w.alive.clone()))
                    else: assert torch.equal(states[-1][0],x)
                    return torch.full((64,),a,device=M.DEV)
                if t==T+1: ys.append(x[:,:480])
                return lg.argmax(1)
            states=[]
            agent=Motion(net,64,'read')
            def step(t,lg,x,h):
                if a==0 and W.DARK<=t<=T:
                    f=agent.observe(x)
                    agent.old=(*agent.cur,lg.argmax(1))
                    if t==T: states.append((x,w.alive.clone(),f[:,:5]))
                if t==T:
                    if a:assert torch.equal(ref[0],x)
                    return torch.full((64,),a,device=M.DEV)
                if t==T+1:ys.append(x[:,:480])
                return lg.argmax(1)
            M.roll(net,w,act=step)
            if not a: ref=states[0]
            w.pool.shutdown()
        _,live,p=ref
        center=lambda v:(v-v.mean(1,keepdim=True))/agent.scale
        y=center(torch.stack(ys,1))
        d=center(p)
        vals=torch.stack([u.square().mean((1,2)) for u in (y,y-d,y-d.roll(1,1))],1)
        rows.extend(vals[live].tolist())
        print(T,vals[live].mean(0).tolist(),flush=True)
    record2=np.array(rows)
    print(len(rows),record2.mean(0),flush=True)
    save('online',rows)
if __name__=='__main__':
    if sys.argv[1]=='test': test()
    else:
        for mode in ('vision','swap'): lives(mode,Motion)
