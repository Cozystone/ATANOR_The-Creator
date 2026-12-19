"""Functional test over simulated baseline lives, including actual nonzero interventions."""
import cohort
from motor import *

@torch.no_grad()
def test():
    agents=[Learner(384,mode) for mode in ['learned','learned','blind']]
    p=torch.randperm(9,device=M.DEV,generator=torch.Generator(device=M.DEV).manual_seed(415))
    net=next(models())[2]
    W.L=130
    w=World(384,4635980)
    edits=[]
    def act(t,lg,x,h):
        xp=x.clone()
        xp[:,482:491]=x[:,482:491][:,p]
        out=agents[0].score(x,lg)
        relabeled=agents[1].score(xp,lg[:,p])
        off=agents[2].score(x,lg)
        torch.testing.assert_close(out[:,p],relabeled,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(off,lg,atol=0,rtol=0)
        edits.append(((out.argmax(1)!=lg.argmax(1))&w.alive).sum())
        return lg.argmax(1)
    M.roll(net,w,act=act)
    w.pool.shutdown()
    print('relabel and remove body associations passed',p.tolist(),int(sum(edits)))
    assert sum(edits)>0
if __name__=='__main__':test()
