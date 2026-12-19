"""BASIS c28ef35 controls2.py innovation/reset, adapted to sparse outcome keys."""
from route import Route
from forks import *

class Adaptive(Route):
    def __init__(self,n,mode):
        super().__init__(n,mode)
        self.noise=torch.full((n,),.25,device=M.DEV)
        self.mass=torch.zeros_like(self.weight)
        self.alarms=torch.zeros(n,2,device=M.DEV)
        self.eye=torch.eye(12,device=M.DEV)

    def write(self,y,a):
        c,visible=self.previous
        dist=(self.keys-c[:,None]).square().sum(2)
        dist.masked_fill_(self.owner!=a[:,None],10.)
        best,k=dist.min(1)
        known=visible&(best<.014)&(y.abs()>.35)
        e=y-self.weight[self.i,k]
        variance=.25/self.mass[self.i,k].clamp_min(1.)
        surprise=known&(e.square()>9*(variance+self.noise))
        if self.mode=='sign':surprise=known&(y*self.weight[self.i,k]<0)
        self.alarms[:,0]+=surprise
        self.alarms[:,1]+=known
        if 'noise' in self.mode:
            # Few events per life. Use a faster running variance than the dense BASIS stream.
            v=(self.noise+.25*(e.square()-variance-self.noise)).clamp(.04,4.)
            self.noise=torch.where(known&~surprise,v,self.noise)
        if 'plain' not in self.mode:
            self.weight.masked_fill_(surprise[:,None],0)
            self.owner.masked_fill_(surprise[:,None],-1)
            self.keys.masked_fill_(surprise[:,None,None],0)
            self.mass.masked_fill_(surprise[:,None],0)
            self.P=torch.where(surprise[:,None,None],self.eye,self.P)
            self.ptr.masked_fill_(surprise,0)
        super().write(y,a)
        use=visible&(y.abs()>.35)
        idx=(self.ptr-1)%12
        fresh=use&((best>=.014)|surprise)
        self.mass[self.i,idx]=torch.where(fresh,1.,self.mass[self.i,idx])
        self.mass[self.i,k]+=(known&~surprise).float()

    def score(self,x,lg):
        if not self.mode.startswith('free'):return super().score(x,lg)
        # No Route motor commands. Reward/penalize a repeated action only by its own
        # predicted outcome, on close calls. Same transform for all nine actions.
        from organ import Organ
        delta=Organ.score(self,x,lg)-lg
        return lg+.4*delta.clamp(-1,.3)

