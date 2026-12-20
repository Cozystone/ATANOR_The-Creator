"""Revalue past changes on physical events only. No action proposal or extra policy."""
from bridge_train import Credit,trial,torch,sys,verify,models
import bridge_train
class Replay(Credit):
    def __init__(self,net,n,mode,step):
        super().__init__(net,n,mode,step)
        self.hist=[]
        self.idx=torch.arange(48,device=self.w.device)
        self.grad=self.w*0
    def see(self,x):
        self.x=x
    def learn(self,h,r,last,live):
        event=(r.abs()>.35)&live
        self.hist.append((self.old,self.prev,last))
        self.hist=self.hist[-48:]
        self.old=h
        self.prev=self.x.clone()
        if len(self.hist)<6 or not event.any():return
        ix=event.nonzero().flatten()
        z=torch.stack([item[1] for item in self.hist],1)[ix]
        a=torch.stack([item[2] for item in self.hist],1)[ix]
        # Weight sensory components by how strongly they distinguish the event
        # from both its aftermath and earlier background, with no channel labels.
        if 'hidden' in self.mode:
            z=torch.stack([item[0] for item in self.hist],1)[ix];after=h[ix]
        else:after=self.x[ix]
        end=z[:,-1]
        baseline=z.mean(1)
        feature=(end-baseline)*(end-after).abs()
        if 'swap' in self.mode:feature=feature.roll(23,1)
        if 'uniform' in self.mode:feature=torch.ones_like(feature)
        potential=((z-baseline[:,None])*feature[:,None]).sum(2)
        growth=potential.diff(dim=1)
        if 'lag' in self.mode:
            growth=growth[:,1:];a=a[:,:-1]
        effort=torch.eye(9,device=z.device)[a[:,:-1]]
        v=(growth[:,:,None]*effort).sum(1)/(2+effort.sum(1))
        if 'flip' in self.mode:v=-v
        v=v*r[ix,None].sign()
        if 'null' in self.mode:v=v*0
        jac=(1-self.u[ix].square())*self.net.far[2].weight[:,:,None]
        direction=jac*v[:,None]
        proposal=self.w[ix]-self.base+self.step*direction/direction.norm(dim=(1,2),keepdim=True).clamp_min(.0001)
        self.w[ix]=self.base+proposal/(proposal.norm(dim=(1,2),keepdim=True)/.25).clamp_min(1)
if __name__=='__main__':
    bridge_train.Credit=Replay
    verify();net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for spec in sys.argv[3:]:
            mode,step=spec.split(':');trial(net,512,seed,mode,float(step))
