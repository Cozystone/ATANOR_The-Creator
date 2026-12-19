"""Online visual servo via action-conditional motion and experienced body events.
No action index is assigned a meaning. The frozen animal supplies initial behavior.
"""
from forks import *

class Learner:
    def __init__(self,n,mode):
        self.mode=mode
        self.i=torch.arange(n,device=M.DEV)
        self.zero=lambda *k:torch.zeros(n,*k,device=M.DEV)
        self.sums=self.zero(9,2)
        self.n=self.zero(9)
        self.lastflow=self.zero(2)
        self.keys=self.zero(12,3)
        self.val=self.zero(12)
        self.use=self.zero(9)
        self.ptr=self.zero().long()
        self.horizon=self.zero(9)
        self.pre=self.zero(9)
        self.cols=torch.arange(16,device=M.DEV)
        self.idx=self.cols[None,4:12]+self.cols[:9,None]-4
        self.center=self.zero()
        self.level=self.zero()

    def learn(self,x,p,neck,area):
        line=p.reshape(len(x),10,16,3)[:,4:9].mean(1)
        a=x[:,482:491]
        y=x[:,480]
        if hasattr(self,'prev'):
            old,head,size,c,valid,ang=self.prev
            diff=(line[:,self.idx]-old[:,None,4:12]).abs().mean((2,3))
            shift=(diff.argmin(1)-4)*.085-(neck-head)
            shift=torch.where(diff.amin(1)<diff[:,4]-1.e-4,shift,torch.zeros_like(shift))
            growth=((area-size)*.1).clamp(-1,1)
            flow=torch.stack([shift,growth],1)
            impulse=flow-.45*self.lastflow
            self.lastflow=flow
            event=valid&(y.abs()>.35)
            w=a*(~event)[:,None]
            self.sums+=w[:,:,None]*impulse[:,None]
            self.n+=w
            self.pre+=event[:,None]*self.horizon
            self.horizon=.65*self.horizon+a
            self.use+=event[:,None]*a
            dist=(self.keys-c[:,None]).square().sum(2)
            best,k=dist.min(1)
            add=best>.014
            k=torch.where(add,self.ptr,k)
            j=self.i
            self.keys[j,k]=torch.where(event[:,None],c,self.keys[j,k])
            self.val[j,k]=torch.where(event,y,self.val[j,k])
            self.ptr=(self.ptr+(event&add).long())%12
            self.center+=event*(ang-self.center)/(self.level+1)
            self.level+=event
        return line

    def score(self,x,lg):
        n=len(x)
        p=x[:,:480].reshape(n,3,160).transpose(1,2)
        neck=x[:,491]*1.571
        bearing=neck[:,None]-(self.cols.repeat(10)-7.5)*.085
        bright=p.amax(2)
        sal=(bright>.68)&(torch.arange(160,device=x.device)[None]>=48)
        area=sal.float().sum(1)
        line=self.learn(x,p,neck,area)
        k=(bright-.35*bearing.abs()-2*(~sal)).argmax(1)
        ang=bearing[self.i,k]
        self.prev=line,neck,area,F.normalize(p[self.i,k],dim=1),sal[self.i,k]&(ang.abs()<.42),ang
        match=(F.normalize(p,dim=2)@self.keys.transpose(1,2)>.996)&sal[:,:,None]
        val=self.val if self.mode!='blind' else self.val*0

        # Predict proximity to an empirically observed outcome-bearing view.
        number=match.sum(1)
        bearing0=(bearing[:,:,None]*match).sum(1)/number.clamp_min(1)
        effects=self.sums/(self.n[:,:,None]+1)
        if self.mode=='wrong':effects=effects.roll(1,1)
        if self.mode=='noflow':effects=effects*0
        yaw,growth=effects.unbind(2)
        prior=self.pre/self.pre.amax(1,True).clamp_min(1)
        prior=prior.masked_fill(self.use>0,0)
        target=bearing0-.35*self.center[:,None]


        # Similarity gradients can point away indefinitely. Seek positive recurrence;
        # penalize negative evidence only for the action implicated by experience.
        pos=val.clamp(0,1)*(number.float()/2).clamp_max(1)
        neg=val.clamp(-1,0)*(number.float()/14).clamp_max(1)
        shape=lambda b: torch.exp(-6*b.square())
        experienced=self.use>0
        current=experienced[self.i,lg.argmax(1)]
        horizon=5 if self.mode!='short' else 3
        proj=target[:,:,None]-horizon*yaw[:,None]
        confidence=self.n/(self.n+2)
        prior=prior if self.mode!='nopre' else prior*0
        likelihood=shape(proj)*(.75+.55*prior[:,None])*confidence[:,None]
        expected=(likelihood*pos[:,:,None]).sum(1)
        expected=expected.masked_fill(experienced,0)
        best=expected.amax(1,True)
        change=(expected==best)*(best*2).clamp(0,.95)
        immediate=(neg*shape(target)).sum(1)
        return lg+change*(~current[:,None])+experienced*immediate.clamp(-1,0)[:,None]
