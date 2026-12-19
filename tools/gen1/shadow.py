"""Audit a sensory counterfactual at the same instant; never execute it."""
from life import *
from instrumental import Credit
import copy
def fork(obj):
    f=copy.copy(obj)
    for k,v in vars(obj).items():
        if torch.is_tensor(v):setattr(f,k,v.clone())
    return f
@torch.no_grad()
def audit(net,seed,mode):
    n=512
    w=Room(n,seed)
    w.mask=False
    g=Learner(n,'learned')
    from rate import Rate
    policy=Rate(n,mode) if 'Rate' in mode else Credit(n,mode)
    prev=torch.zeros(n,net.hid,device=M.DEV)
    actions=[]
    def choose(t,lg,x,h):
        nonlocal prev
        flat=x.clone()
        flat[:,:480]=torch.nn.functional.avg_pool2d(neckless(w),4).flatten(1)
        alt=fork(g).score(flat,M.logits9(net,net.cell(flat,prev),flat))
        real=g.score(x,lg)
        if mode.startswith('agent'):
            b=fork(policy).act(flat,alt)
            a=policy.act(x,real)
        else:b,a=alt.argmax(1),real.argmax(1)
        actions.append(torch.stack([a,b],1))
        prev=h.clone()
        return a
    M.roll(net,w,act=choose)
    w.pool.shutdown()
    z=torch.stack(actions,1).cpu().numpy()
    before=np.load(dst/f'life{seed}_{mode}.npz')['z']
    np.testing.assert_array_equal(before[:,:,1],z[:,:,0])
    neck=np.isin(z[:,:,0],[5,6])&(before[:,:,0]>0)
    changed=(z[:,:,1]!=z[:,:,0])&(before[:,:,0]>0)
    new=changed&(before[:,:,5]>0)
    print(mode,changed.sum(),new.sum(),(neck[:,:-1]&new[:,1:]).sum(),flush=True)
    np.savez_compressed(dst/f'shadow{seed}_{mode}.npz',z=z.astype(np.int8))
if __name__=='__main__':
    verify()
    net=next(models())[2]
    for m in (sys.argv[1:] or ['original','agent']):audit(net,9543100,m)
