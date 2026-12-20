"""Learn which changes precede a bodily event; write only existing far.0 synapses."""
from bridge_room import *
class Credit:
    def __init__(self,net,n,mode,step):
        self.mode=mode;self.step=step
        self.net=net; self.base=net.far[0].weight[:,128:].detach()
        self.w=self.base.repeat(n,1,1)
        self.trace=torch.zeros(n,128,device=M.DEV)
        self.slow=self.trace.clone(); self.goal=self.trace.clone()
        self.old=None
        self.i=torch.arange(n,device=M.DEV)
        self.count=torch.zeros(n,9,device=M.DEV)
        self.auc=self.count.clone()
        self.mean=torch.zeros(n,9,128,device=M.DEV)
    def score(self,h):
        f=self.net.far
        self.u=((h@f[0].weight[:,:128].T+f[0].bias)[:,:,None]+self.w).tanh()
        return (self.u*f[2].weight[:,:,None]).sum(1)+f[2].bias
    def learn(self,h,r,last,live):
        if self.old is None:
            self.old=h;return
        i=self.i
        # Last state was observed before the motor command. Avoid post-contact leakage.
        delta=h-self.old
        self.trace.lerp_(self.old,.28); self.slow.lerp_(self.old,.035)
        event=(r.abs()>.35)&live
        precursor=self.trace-self.slow
        if 'diff' in self.mode:precursor=self.old-self.trace
        if 'shift' in self.mode:precursor=precursor.roll(37,1)
        if 'none' in self.mode:precursor=precursor*0
        self.goal=torch.where(event[:,None],.6*self.goal+torch.nn.functional.normalize(precursor)*r.sign()[:,None],self.goal)
        if 'reverse' in self.mode: self.goal=torch.where(event[:,None],self.goal.neg(),self.goal)
        keep=live&~event
        self.mean[i,last]+=delta*keep[:,None]
        self.count[i,last]+=keep
        direction=(self.mean/(self.count[:,:,None]+6))@self.goal[:,:,None]
        value=direction.squeeze(2)
        if 'local' in self.mode:
            value=value*((self.goal*(self.old-self.slow)).sum(1,keepdim=True)/2).clamp(0,1)
        if 'swap' in self.mode:value=value.roll(1,1)
        if 'opposite' in self.mode:value=-value
        v=value/value.norm(dim=1,keepdim=True).clamp_min(.05)
        jac=(1-self.u.square())*self.net.far[2].weight[:,:,None]
        target=self.base+self.step*v[:,None]*jac/jac.square().sum(1,keepdim=True).clamp_min(.1)
        self.w.lerp_(target,.22)
        self.old=h

@torch.no_grad()
def trial(net,n,seed,mode,step):
    w=World(n,seed);g=Learner(n,'learned');c=Credit(net,n,mode,step)
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);log=[]
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        j=torch.cat([h[:,None].expand(-1,9,-1),eye.expand(n,-1,-1)],2)
        f=c.score(h)
        if hasattr(c,"see"):c.see(x)
        if t:c.learn(h,r,a,w.alive)
        else:c.old=h;c.prev=x
        original=net.far(j).squeeze(2)
        f=torch.where((c.w==c.base).all((1,2))[:,None],original,c.score(h))
        a=g.score(x,net.pre(j)[:,:,480]+f).argmax(1)
        last=eye[a]*w.alive[:,None]
        log.append(torch.stack([a,w.alive],1))
        r=10*w.step(a)[0]
    w.pool.shutdown()
    y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    print(mode,step,seed,y.sum(0),flush=True)
    np.savez_compressed(dst/f'bridge_{seed}_{mode}_{step}.npz',y=y,log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for spec in sys.argv[3:]:
            mode,step=spec.split(':')
            trial(net,512,seed,mode,float(step))

