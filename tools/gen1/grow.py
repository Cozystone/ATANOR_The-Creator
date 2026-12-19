"""Protected development and same-history independent release probes."""
from assay import World,M,W,torch,np,models,verify,dst,Learner,sys
import copy
class Life:
    def __init__(s,n,seed,net,mode):
        s.w=World(n,seed)
        s.net=net
        s.g=Learner(n,'learned')
        s.h=torch.zeros(n,net.hid,device=M.DEV)
        s.felt=torch.zeros(n,device=M.DEV)
        s.last=torch.zeros(n,9,device=M.DEV)
        s.motor=None
        if mode!='original':
            from soma import Soma
            s.motor=Soma(n,mode)
    def fork(s):
        w=s.w
        other=copy.deepcopy(s,{id(s.net):s.net,id(w.pool):w.pool,id(w.m):w.m,id(w.d):[copy.copy(d) for d in w.d]})
        assert not np.shares_memory(w.d[0].qpos,other.w.d[0].qpos)
        return other
    def segment(s,steps,protect=False):
        w=s.w
        count=torch.zeros(w.n,9,device=M.DEV)
        changed=torch.zeros_like(w.store)
        for _ in range(steps):
            x=M.sense9(w.picture(),s.felt,w.store,s.last,w.body())
            s.h=s.net.cell(x,s.h)
            z=s.g.score(x,M.logits9(s.net,s.h,x))
            a=z.argmax(1)
            if s.motor is not None:
                b=s.motor.act(x,z)
                changed+=w.alive*(b!=a)
                a=b
            s.last=torch.nn.functional.one_hot(a,9).float()*w.alive[:,None]
            count+=s.last
            r,_,_=w.step(a)
            s.felt=r*10
            if protect:
                assert w.alive.all()
                w.store.clamp_(min=.15)
            elif not w.alive.any():break
        return torch.cat([torch.stack([w.alive,w.meals,w.harms,w.store,changed],1),count],1).cpu().numpy()
@torch.no_grad()
def grow(net,mode,n,seed):
    s=Life(n,seed,net,mode)
    res={}
    def record(name,x):
        res[name]=x
        print(mode,name,x.sum(0)[:5],x[:,10:12].sum(),flush=True)
    for age in [0,384,1536,3456]:
        if age:
            record('child'+str(age),s.segment(age-s.w.t,True))
        for reset in (['keep','reset'] if age else ['keep']):
            u=s.fork()
            u.w.store.fill_(.5)
            if reset=='reset':u.g=Learner(n,'learned')
            record(reset+str(age),u.segment(384))
            del u
        np.savez_compressed(dst/f'grow{seed}_{mode}.npz',**res)
    s.w.pool.shutdown()
if __name__=='__main__':
    verify()
    assert not W.MISS and not W.AGENCY
    grow(next(models())[2],sys.argv[1],128,9684000)
