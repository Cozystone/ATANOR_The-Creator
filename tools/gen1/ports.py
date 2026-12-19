"""Sensorimotor identification in an evaluation copy. Hidden wiring only at plant boundary."""
from assay import World,M,torch,np,models,verify,dst,Learner,sys
def turn(a):return (a==2)|(a==3)
def swap(a,flag):return torch.where(flag&turn(a),5-a,a)
@torch.no_grad()
def run(net,seed,n,mode,ref=None,variant=False):
    kid=mode=='child'
    w=World(n,seed+300 if kid else seed)
    if kid:
        w.val.zero_()
        w.role.fill_(1)
    g=Learner(n,'learned')
    zero=lambda:torch.zeros(n,device=M.DEV)
    actual=(torch.arange(n,device=M.DEV)%2==1)&(not kid)
    if variant:
        birth=torch.arange(n,device=M.DEV)%4>=2
        if variant=='var':actual=birth if kid else birth^actual
    flag=actual if mode=='oracle' else zero().bool()
    lag=[zero(),zero()]
    counts=zero()
    strength=zero()
    sham=zero()
    history=[]
    past=[]
    def choose(t,lg,x,h):
        nonlocal counts,strength,flag,sham
        a=g.score(x,lg).argmax(1)
        v=x[:,491]
        impulse=(v-2*lag[1]+lag[0]).clamp(-.012,.012)
        lag[:]=[lag[1],v]
        if past:
            last=past[-1]
            valid=turn(last)&w.alive&(t>w.dark)
            sign=lambda j:(j==2).float()-(j==3).float()
            strength+=valid*sign(last)*impulse
            if len(past)>7:sham+=sign(past[-8])*impulse*(t>w.dark+7)
            counts+=valid
            if mode in ('match','shift','constant','other','late'):
                flag=torch.where(counts==(20 if mode=='late' else 3),ref*strength<0,flag)
        cmd=swap(a,flag)
        past.append(cmd)
        history.append(torch.stack([counts,strength,w.meals,w.alive,flag,cmd],1))
        # efference copy stays in canonical coordinates; the plant acts on the physical command
        return a
    if variant=='sense':
        regular=w.body
        def wired():
            b=regular().clone()
            b[:,0]*=1-2*birth.float()
            return b
        w.body=wired
    physical=w.step
    def step(a):
        return physical(swap(past[-1],actual))
    w.step=step
    length=M.W.L
    try:
        if kid:M.W.L=128
        M.roll(net,w,act=choose)
    finally:M.W.L=length
    del w.step
    w.pool.shutdown()
    traj=torch.stack(history,1).cpu().numpy()
    end=torch.stack([w.alive,w.meals,w.harms,strength,sham],1).cpu().numpy()
    if kid:assert (end[:,1:3]==0).all() and end[:,0].min()==1
    if variant=='sense':del w.body
    prefix=variant or 'ports'
    np.savez_compressed(dst/f'{prefix}{seed}_{mode}.npz',traj=traj,end=end)
    print(seed,mode,end[:,:3].sum(0),end[::2,0].sum(),end[1::2,0].sum(),flush=True)
    return strength,sham
if __name__=='__main__':
    verify()
    net=next(models())[2]
    seed=int(sys.argv[1])
    if len(sys.argv)>2:
        variant='sense' if sys.argv[2]=='sense' else 'var'
        ref,sham=run(net,seed,512,'child',variant=variant)
        for arm,x in [('naive',ref),('match',ref),('constant',-torch.ones_like(ref)),('other',ref.roll(1)),('late',ref)]:
            run(net,seed,512,arm,x,variant)
        sys.exit()
    ref,sham=run(net,seed,512,'child')
    for mode in ('naive','match','shift','oracle'):run(net,seed,512,mode,sham if mode=='shift' else ref)
