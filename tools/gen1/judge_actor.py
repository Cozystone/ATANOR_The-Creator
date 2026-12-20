"""Actor credit inside the existing future-value MLP. Traces never enter inference."""
from core_select import *
class Plastic:
    def __init__(self,net,n,rule,step):
        self.rule=rule;self.step=step
        self.base=net.far[0].weight[:,128:].detach()
        self.w=self.base.repeat(n,1,1)
        self.slow=self.w*0;self.fast=self.w*0;self.tag=self.w*0
        self.net=net
        self.read=net.far[2].weight.expand(n,-1).clone()
        self.acc=self.read*0
        self.prevread=self.read*0
        self.credit=self.read*0
        self.count=torch.zeros(n,device=M.DEV)
        self.hits=self.count.clone()
        self.v=self.count.clone()
        self.r=self.count.clone()
        self.old=self.w*0
    def scores(self,h):
        m=self.net
        common=m.far[0].bias+h@m.far[0].weight[:,:128].T
        u=(common[:,:,None]+self.w).tanh()
        self.u=u 
        self.j=(1-u.square())*m.far[2].weight[:,:,None]
        return (u*self.read[:,:,None]).sum(1)+m.far[2].bias
    def learn(self,a,r,z,al):
        if self.rule in ('fixed','scale','both'):return
        one=torch.eye(9,device=a.device)[a]
        if self.rule.startswith('fit'):
            val=self.f.gather(1,a[:,None]).squeeze(1)
            diff=self.r+.97*val-self.v
            self.v=val;self.r=r
            q=self.u.gather(2,a[:,None,None].expand(-1,64,1)).squeeze(2)
            adv=q-self.u.mean(2)
            if 'full' in self.rule:adv=q
            recent=self.prevread*diff.clamp(-1,1)[:,None]
            self.prevread=self.prevread*.8+adv
            # past update predicted to lower this later squared error when aligned
            confirm=self.credit*recent
            self.hits+=((confirm.sum(1)>0)&al).float()
            self.count+=al
            if 'shuffle' in self.rule:confirm=confirm.roll(19,1)
            if 'test' in self.rule:
                recent=recent*(confirm>0)
            if 'rev' in self.rule:recent=-recent
            if 'other' in self.rule:recent=recent.roll(1,0)
            self.credit=.92*self.credit+self.prevread*diff[:,None]
            anchor=self.net.far[2].weight
            delta=.992*(self.read-anchor)+self.step*recent/recent.norm(dim=1,keepdim=True).clamp_min(.25)
            self.read=anchor+delta/(delta.norm(dim=1,keepdim=True)/.8).clamp_min(1)
            return
        grad=self.j*(one-z.div(.18).softmax(1))[:,None]
        self.slow.lerp_(grad,.025)
        past=self.fast-self.slow
        self.fast.lerp_(grad,.22)
        if 'now' in self.rule:past=self.fast-self.slow
        if 'raw' in self.rule:past=self.fast
        event=((r.abs()>.35)&al)[:,None,None]
        current=past*r.sign()[:,None,None]
        if self.rule.startswith('td'):
            # Previous judgment vs observed physical change and the next chosen value.
            val=z.max(1).values
            error=self.r+.97*val-self.v
            self.v=val;self.r=r
            event=al[:,None,None]
            current=self.old*error.clamp(-1,1)[:,None,None]
            self.old=grad if 'one' in self.rule else self.old*.8+grad
        gain=self.tag*current
        self.hits+=((gain.sum((1,2))>0)&event[:,0,0]).float()
        self.count+=event[:,0,0]
        d=current
        if 'agree' in self.rule:d=current*(gain>0)
        if 'check' in self.rule:d=current+torch.where(gain<0,-self.tag,self.tag)*.5
        if 'reverse' in self.rule:d=-d
        if self.rule.startswith('td'):
            delta=.99*(self.w-self.base)+self.step*d
        else:
            delta=self.w-self.base+self.step*d/d.norm(dim=(1,2),keepdim=True).clamp_min(.02)
        self.w=torch.where(event,self.base+delta/(delta.norm(dim=(1,2),keepdim=True)/.32).clamp_min(1),self.w)
        self.tag=torch.where(event,current,self.tag)

@torch.no_grad()
def life(net,seed,n,mode,step,T=384):
    w=World(n,seed);g=Learner(n,'learned')
    pl=Plastic(net,n,mode,step)
    eye=torch.eye(9,device=M.DEV);h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    logs=[];used=torch.zeros(n,dtype=torch.bool,device=M.DEV)
    for t in range(T):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        j=torch.cat([h[:,None].expand(-1,9,-1),eye.expand(n,-1,-1)],2)
        p=net.pre(j)[:,:,480]
        native=p+net.far(j).squeeze(2)
        f=pl.scores(h)

        # Use original implementation for untouched columns and changed components alike.
        z=torch.where((pl.w==pl.base).all((1,2))[:,None],native,p+f)
        pl.f=p+f
        if mode.startswith('fit'):
            z=torch.where((pl.read==net.far[2].weight).all(1)[:,None],native,pl.f)
            if 'first' in mode:z=torch.where(used[:,None],native,z)
        if mode=='scale':z=p+f*step
        if mode=='both':z=native*step
        # Evaluate the frozen counterfactual without mutating the real learner.
        if 'first' in mode:
            gs=copy.copy(g)
            for key,v in vars(g).items():
                if torch.is_tensor(v):setattr(gs,key,v.clone())
            old=gs.score(x,native)
            s=g.score(x,z)
            used|=old.argmax(1)!=s.argmax(1)
        else:s=g.score(x,z)
        a=s.argmax(1)
        al=w.alive.clone();last=eye[a]*al[:,None]
        logs.append(torch.stack([al,a,(s-z+native).argmax(1),w.store],1))
        r=10*w.step(a)[0]
        pl.learn(a,r,s,al)
    w.pool.shutdown()
    end=torch.stack([w.alive,w.meals,w.harms,pl.count,pl.hits],1).cpu().numpy()
    log=torch.stack(logs,1).cpu().numpy()
    print(seed,mode,step,end.sum(0),((log[:,:,1]!=log[:,:,2])*log[:,:,0]).sum(),flush=True)
    np.savez_compressed(dst/f'judge_{seed}_{mode}_{step}.npz',end=end,log=log[:,:,:3].astype(np.int8))
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for m in sys.argv[4:]:
            name,step=m.split(':')
            life(net,seed,int(sys.argv[3]),name,float(step))




