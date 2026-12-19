"""Visual motion-only action effects. Estimate image velocity from local derivatives."""
from motion import *
class Impulse(Motion):
    decay=.7
    def __init__(self,net,n,mode):
        self.net,self.n,self.mode=net,n,mode
        self.i=torch.arange(n,device=M.DEV)
        self.scale=net.var()[:480].sqrt()
        self.velocity=torch.zeros(n,2,device=M.DEV)
        self.total=torch.zeros(n,9,2,device=M.DEV)
        self.samples=torch.full((n,9,1),3.,device=M.DEV)
        self.old=None
    def observe(self,x):
        q=x[:,:480]
        y=F.pad(q.reshape(-1,3,10,16),(1,1,1,1),mode='replicate')
        p=.5*torch.stack([y[:,:,1:-1,2:]-y[:,:,1:-1,:-2],y[:,:,2:,1:-1]-y[:,:,:-2,1:-1]],-1).reshape(-1,480,2)
        if self.old is not None:
            z,b,a=self.old
            gram=b.transpose(1,2)@b
            gram.diagonal(dim1=1,dim2=2).add_(.1)
            speed=torch.linalg.solve_ex(gram,b.transpose(1,2)@(q-z).unsqueeze(2))[0][:,:,0].clamp(-1,1)
            self.total[self.i,a]+=speed-self.decay*self.velocity
            self.samples[self.i,a]+=1
            self.velocity=speed
        self.cur=q,p
        return (self.total/self.samples)@p.transpose(1,2)
    def decide(self,t,lg,x,h,delta):
        return super().decide(t,lg,x,h,delta.roll(1,1) if self.mode=='wrong' else delta)
class Raw(Impulse):
    decay=0.
if __name__=='__main__':
    if sys.argv[1]=='test':
        for cls in [Impulse,Raw]:
            for seed in [625000,626000]:
                test(cls,seed,cls.__name__+str(seed))
    else:
        for k in ['impulse','wrong']: lives(k,Impulse,int(sys.argv[1]))
