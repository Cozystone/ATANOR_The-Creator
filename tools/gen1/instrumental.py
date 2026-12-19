"""Experimental copy: eligibility for an action through subsequent sensory decisions."""
from assay import torch,M
class Credit:
    def __init__(self,n,mode):
        self.mode=mode
        self.w=torch.zeros(n,9,device=M.DEV)
        self.trace=self.w.clone()
        self.pending=self.w.clone()
        self.prev=None
    def act(self,x,z):
        # The base scores are the animal's own inherited behavior.
        # Only earned positive bodily outcomes supply a residual preference.
        y=x[:,480].clamp(0,1)
        self.w+=y[:,None]*self.trace
        old=x[:,482:491]
        rgb=x[:,:480].reshape(len(x),3,160).transpose(1,2)[:,48:]
        if self.prev is not None:
            unit=torch.nn.functional.normalize
            match=unit(rgb,dim=2)@unit(self.prev,dim=2).transpose(1,2)
            new=((rgb.amax(2)>.68)&~((match>.996)&(self.prev.amax(2)>.68)[:,None]).any(2)).any(1)
            switch=z.argmax(1)!=old.argmax(1)
            self.pending=.75*self.pending+old
            gate=new&switch
            if self.mode=='agentPlain':gate=switch
            self.trace=.94*self.trace+gate[:,None]*self.pending
        self.prev=rgb
        w=self.w
        if self.mode=='agentWrong':w=w.roll(1,1)
        return (z+.5*w/(1+w)).argmax(1)
