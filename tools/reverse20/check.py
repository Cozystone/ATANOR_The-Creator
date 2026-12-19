"""White-box checks of the implant only. No room identity or role supplied."""
import trial
from doubt import Adaptive
from forks import *

def test():
    n=9
    a=torch.arange(n,device=M.DEV)
    c=torch.eye(3,device=M.DEV)
    for mode in ('reset','noise','freenoise'):
        net=Adaptive(n,mode)
        def encounter(j,r):
            net.previous=(c[j].expand(n,-1),torch.ones_like(a,dtype=torch.bool))
            net.write(torch.full((n,),float(r),device=M.DEV),a)
        encounter(0,2.5)
        encounter(1,-1.1)
        encounter(0,2.3)
        assert not net.alarms[:,0].any()
        assert (net.weight[:,0]>2).all() and (net.weight[:,1]<-1).all()
        encounter(0,-1.1)
        assert (net.alarms[:,0]==1).all()
        assert (net.weight[:,0]<-1).all() and not net.weight[:,1:].any()
        assert torch.equal(net.owner[:,0],a)
        print(mode,'contradiction ok')
    # Relabel all nine motor channels separately for the added score.
    rng=torch.Generator(device=M.DEV).manual_seed(2026)
    p=torch.randperm(9,device=M.DEV,generator=rng)
    left,right=Adaptive(n,'freenoise'),Adaptive(n,'freenoise')
    for t in range(48):
        x=torch.rand((n,497),device=M.DEV,generator=rng)
        x[:,480]=torch.randn(n,device=M.DEV,generator=rng)
        x[:,482:491]=torch.eye(9,device=M.DEV).roll(t,0)
        xp=x.clone()
        xp[:,482:491]=x[:,482:491][:,p]
        lg=torch.rand((n,9),device=M.DEV,generator=rng)
        torch.testing.assert_close(left.score(x,lg)[:,p],right.score(xp,lg[:,p]))
    print('action permutation ok')
if __name__=='__main__':test()
