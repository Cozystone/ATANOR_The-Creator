"""Post hoc autonomous nursery. No policy logits or image enters the nursery motor."""
import sys
from grow import Life,torch,np,M,Learner,models,verify,dst
class Nursery:
    def __init__(s,n,mode):
        s.mode=mode
        # static anatomical heterogeneity, never sampled during decisions
        gen=torch.Generator(device=M.DEV).manual_seed(75121)
        s.c=torch.randn(n,9,7,generator=gen,device=M.DEV)/7**.5
        s.u=torch.zeros(n,9,device=M.DEV)
        s.f=s.u.clone()
    def act(s,x,z):
        b=x[:,491:]
        if s.mode=='open':b=b*0
        drive=torch.cat([1-x[:,481:482],b],1)
        if s.mode=='rest':drive=drive*0
        s.f=.93*s.f+x[:,482:491]
        if s.mode=='static':s.f.zero_()
        current=(s.c@drive[:,:,None]).squeeze(2)
        effective=current/(1+.14*s.f) if 'div' in sys.argv else current-.14*s.f
        s.u=.65*s.u+.35*torch.tanh(effective)
        return s.u.argmax(1)
@torch.no_grad()
def run():
    verify()
    net=next(models())[2]
    modes=['rest','body','open'] if 'div' in sys.argv else ['body','open','static','rest','usual']
    prefix='div' if 'div' in sys.argv else 'nursery'
    for mode in modes:
        s=Life(256,9687400,net,'original')
        if mode!='usual':s.motor=Nursery(256,mode)
        child=s.segment(384,True)
        s.motor=None
        arms={}
        for name in ['keep','reset']:
            u=s.fork()
            u.w.store.fill_(.5)
            if name=='reset':u.g=Learner(256,'learned')
            arms[name]=u.segment(384)
            del u
        s.w.pool.shutdown()
        print(mode,child[:,1:3].sum(0),child[:,10:12].sum(),(child[:,5:]>0).sum(1).mean(),[v[:,0].sum() for v in arms.values()],flush=True)
        np.savez_compressed(dst/f'{prefix}_{mode}.npz',child=child,**arms)
        del s
if __name__=='__main__':run()
