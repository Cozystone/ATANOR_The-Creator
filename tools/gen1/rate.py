"""Estimate action-specific fraction of past sensory onsets followed by bodily gains."""
from assay import torch,M
class Rate:
    def __init__(self,n,mode):
        self.mode=mode
        self.tr=torch.zeros(n,9,device=M.DEV)
        self.hits=self.tr.clone()
        self.total=self.tr.clone()
        self.prev=None
    def act(self,x,z):
        y=x[:,480]
        self.hits+=(y>0.35)[:,None]*self.tr
        self.tr*=.95*(y.abs()<=.35)[:,None]
        rgb=x[:,:480].reshape(len(x),3,160).transpose(1,2)[:,48:]
        seen=(rgb.amax(2)>.68).any(1)
        if self.prev is not None:
            # First view after an empty field, credited to preceding movement.
            e=(~self.prev)&seen
            if 'Plain' in self.mode:e=~self.prev
            event=e[:,None]*x[:,482:491]
            self.total+=event
            self.tr+=event
        self.prev=seen
        weight=self.hits/(self.total+1)
        if 'Wrong' in self.mode:weight=weight.roll(1,1)
        return (z+2*weight*(~seen)[:,None]).argmax(1)
