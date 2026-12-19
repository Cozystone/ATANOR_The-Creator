"""Exploratory assessment only. No mutation of the tagged model."""
from assay import TestRoom, Learner, M, torch, np, models, verify, dst, sys
arms='original clear veto decay age uncertainty random weak fresh base'.split()
class Audit(Learner):
    def __init__(s,n,arm):
        super().__init__(n,'learned')
        s.arm=arm
        s.debt=s.zero(12)
        s.age=s.zero(12)
        s.count=s.zero(12)
        s.idle=s.zero(9)
        s.last=s.zero(12)-100
        s.clock=0
    def learn(s,x,p,neck,area):
        old=s.val.clone()
        check=torch.zeros_like(old,dtype=torch.bool)
        if hasattr(s,'prev'):
            c,valid=s.prev[3:5]
            d,j=(s.keys-c[:,None]).square().sum(2).min(1)
            check[s.i,torch.where(d>.014,s.ptr,j)]=valid&(x[:,480].abs()>.35)
        line=super().learn(x,p,neck,area)
        revisit=check&(old!=0)
        s.retest=revisit.any(1)
        s.correct=(revisit&(old*s.val<0)).any(1)
        s.link=(revisit&(s.clock-s.last<=16)).any(1)
        s.debt=(s.debt*(~check))
        s.age=(s.age+1)*(~check)
        s.count=torch.where(check,1+s.count*(old*s.val>0),s.count)
        s.last.masked_fill_(check,-100)
        s.raw=s.val.clone()
        if s.arm in ('veto','visible'):s.val=s.val/(1+s.debt)
        if s.arm=='decay':s.val=s.val*torch.exp2(-s.age/32)
        if s.arm=='uncertainty':s.val=s.val*s.count/(s.count+2)
        if s.arm=='weak':s.val=s.val*.25
        return line
    def decide(s,x,lg):
        z=s.score(x,lg)
        s.val=s.raw
        if s.arm=='age':z=z+.025*s.idle.sqrt()
        a=z.argmax(1)
        s.idle+=1
        s.idle[s.i,a]=0
        diff=a!=lg.argmax(1)
        p=x[:,:480].reshape(len(x),3,160).transpose(1,2)[:,48:]
        seen=(((torch.nn.functional.normalize(p,dim=2)@s.keys.transpose(1,2))>.996)&(p.amax(2)>.68)[:,:,None]).any(1)
        s.debt+=seen if s.arm=='visible' else seen*diff[:,None]
        s.last.masked_fill_(seen&diff[:,None],s.clock)
        s.clock+=1
        return a,diff

@torch.no_grad()
def run(net,law,arm):
    n=512
    seed=8710000+1000*['color','order','time','place'].index(law)
    w=TestRoom(n,seed,law,500 if law=='color' else 96)
    rng=torch.Generator(device=M.DEV).manual_seed(seed+65)
    g=Audit(n,arm)
    rows=[]
    def choose(t,lg,x,h):
        nonlocal g
        if t==96 and arm in ('clear','fresh'):g=Audit(n,'veto' if arm=='fresh' else 'original')
        if t==96:rows.append(torch.stack([w.alive.float(),w.meals,w.harms],1))
        a,diff=g.decide(x,lg)
        if arm=='base':a=lg.argmax(1)
        if arm=='random':
            a=torch.where(torch.rand(n,device=M.DEV,generator=rng)<.02,torch.randint(9,(n,),device=M.DEV,generator=rng),a)
        if 96<=t<160:
            stats.add_(torch.stack([diff,g.retest,g.correct,g.link],1)*w.alive[:,None])
        if t==160:rows.append(torch.stack([w.alive.float(),w.meals,w.harms],1))
        return a
    stats=g.zero(4)
    orig=w.step
    hits=g.zero()
    def step(a):
        t=w.t
        res=orig(a)
        if 96<=t<160:hits.add_(res[1]>=0)
        return res
    w.step=step
    M.roll(net,w,act=choose)
    del w.step  # release closure holding native room allocations before next arm
    w.pool.shutdown()
    r=torch.cat([*rows,torch.stack([w.alive.float(),w.meals,w.harms],1),stats,hits[:,None]],1).cpu().numpy()
    np.savez_compressed(dst/f'probe_{law}_{arm}.npz',r=r,seed=seed)
    print(law,arm,r[:,6].sum(),flush=True)
if __name__=='__main__':
    verify()
    net=next(models())[2]
    for arm in (sys.argv[2:] or arms):
        if sys.argv[1]=='color' and arm in ('clear','fresh'):continue
        run(net,sys.argv[1],arm)
