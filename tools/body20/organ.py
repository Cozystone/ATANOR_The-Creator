"""Online organ. Reads sense9 and scores, never the simulator or branch labels."""
from forks import *

class Organ:
    def __init__(self,n,mode):
        self.mode=mode
        self.i=torch.arange(n,device=M.DEV)
        self.history=[]
        self.f=torch.zeros(n,9,device=M.DEV)
        self.count=torch.full_like(self.f,8.)
        # independent4_final, Genome afb0f46. Adaptive visual dictionary replaces 32 fixed features.
        self.P=torch.eye(12,device=M.DEV).repeat(n,1,1)
        self.weight=torch.zeros(n,12,device=M.DEV)
        self.keys=torch.zeros(n,12,3,device=M.DEV)
        self.owner=torch.full((n,12),-1,device=M.DEV)
        self.ptr=torch.zeros_like(self.i)

    def write(self,y,a):
        i=self.i
        c,visible=self.previous
        good=(y.abs()>.35)&visible
        dist=(self.keys-c[:,None]).square().sum(2)
        dist.masked_fill_(self.owner!=a[:,None],10.)
        best,idx=dist.min(1)
        idx=torch.where(best<.014,idx,self.ptr)
        self.keys[i,idx]=torch.where(good[:,None],c,self.keys[i,idx])
        self.owner[i,idx]=torch.where(good,a,self.owner[i,idx])
        self.ptr=(self.ptr+(good&(best>=.014)).long())%12
        # Soft local feature, normalized full correction on surprise.
        z=torch.exp(-(self.keys-c[:,None]).square().sum(2)/.009)
        z=z*good[:,None]*(self.owner==a[:,None])
        d=(self.P@z.unsqueeze(2)).squeeze(2)
        mass=(z*d).sum(1)
        self.P-=d[:,:,None]*d[:,None,:]/(1+y.square()+mass)[:,None,None]
        self.weight+=((y-(z*self.weight).sum(1))/mass.clamp_min(1e-6))[:,None]*d

    def score(self,x,lg):
        i=self.i
        y=x[:,480]
        a=x[:,482:491].argmax(1)
        self.history.append((a,y))
        if len(self.history)==5:
            start=self.history[0][0]
            future=sum(r for _,r in self.history)
            self.history.pop(0)
            self.f[i,start]+=future
            self.count[i,start]+=1
        estimate=self.f/self.count
        delta=(estimate-estimate.mean(1,True)).clamp(-.12,.12)*.45
        if self.mode.startswith('body'):
            return lg+(delta.roll(1,1) if self.mode.endswith('wrong') else delta)
        if hasattr(self,'previous'):self.write(y,a)
        # Project head pixels onto trunk bearing. Select the brightest central patch.
        pic=x[:,:480].reshape(-1,3,10,16).flatten(2).transpose(1,2)
        col=torch.arange(160,device=x.device)%16
        bearing=x[:,491:492]*1.571-(col-7.5)*.085
        bright=pic.amax(2)
        sal=(bright>.68)&(col[None]>=0)&((torch.arange(160,device=x.device)//16)>=3)
        k=(bright-.35*bearing.abs()-2*(~sal)).argmax(1)
        self.previous=(F.normalize(pic[i,k],dim=1),sal[i,k]&(bearing[i,k].abs()<.42))
        visual=F.normalize(pic,dim=2)
        sim=visual@self.keys.transpose(1,2)
        matched=(sim>.996)&sal[:,:,None]&(self.owner[:,None]>=0)
        near=matched&(bearing.abs()[:,:,None]<.28)
        contact=(near.sum(1)/13.).clamp(max=1)
        val=self.weight.clamp(-1.5,1.5)
        bonus=torch.zeros_like(lg)
        bonus.scatter_add_(1,self.owner.clamp_min(0),val*contact)
        delta=delta+bonus.clamp(-1,1)
        if self.mode.startswith('guide'):
            # Explicit motor prior, not learned. Only follow an experienced positive appearance.
            target=(matched&(val[:,None]>.35)).any(2)
            num=target.sum(1)
            angle=(bearing*target).sum(1)/num.clamp_min(1)
            motor=torch.where(angle.abs()<.22,1,torch.where(angle>0,2,3))
            delta[i,motor]+=((num>=2)&(bonus.max(1).values<.8)).float()*.85
            delta[:,2]+=(bonus.min(1).values<-.35).float()*.65
        return lg+(delta.roll(1,1) if self.mode.endswith('wrong') else delta)
