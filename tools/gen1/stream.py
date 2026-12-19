"""Held-out continuity challenge. The interface sees no world clock, rule, role or switch."""
from assay import M,World,torch,np,models,verify,dst,Learner,sys
from ports import turn,swap
class Interface:
    def __init__(s,n,mode):
        s.mode=mode
        s.zero=torch.zeros(n,device=M.DEV)
        s.count=s.zero.clone();s.ref=s.zero.clone();s.fast=s.zero.clone()
        s.flip=s.zero.bool()
        s.lag=[s.zero,s.zero]
        s.last=s.zero.long();s.older=s.last; s.first=s.zero.clone()
    def command(s,x,a):
        angle=x[:,491]
        sign=(s.last==2).float()-(s.last==3).float()
        effect=sign*(angle-2*s.lag[1]+s.lag[0]).clamp(-.012,.012)
        s.lag[:]=[s.lag[1],angle]
        # Low-amplitude samples include the unresponsive dark period.
        valid=effect.abs()>1.e-4
        onset=s.mode.startswith('onset')
        if onset:
            # Estimate impulse only on a new command, with no preceding horizontal neck act.
            valid=valid&(s.last!=s.older)&(s.older!=5)&(s.older!=6)
            valid=valid&(effect.abs()>.004)
            s.first=torch.where(valid&(s.count==0),effect,s.first)
        s.count+=valid
        s.ref+=effect*valid*(s.count<=8)
        rate=.08 if s.mode=='slow' else .32
        s.fast=torch.where(valid,(1-rate)*s.fast+rate*effect,s.fast)
        ref=s.ref
        if s.mode=='constant':ref=s.zero-.06
        if s.mode=='other':ref=ref.roll(1)
        decide=(s.count>8)&(s.fast.abs()>.003)
        if onset:
            ref=s.first
            if s.mode=='onsetFixed':ref=s.zero-.01
            if s.mode=='onsetOther':ref=ref.roll(1)
            if s.mode=='onsetBalanced':
                i=torch.arange(len(ref),device=ref.device)
                ref=ref[i^torch.where((i&4)>0,6,4)]
            decide=valid&(s.count>1)
            s.fast=effect
        s.flip=torch.where(decide,s.fast*ref<0,s.flip)
        if s.mode=='none':s.flip.zero_()
        s.older=s.last; s.last=swap(a,s.flip)
        return s.last

@torch.no_grad()
def test(net,seed,mode):
    n=512
    w=World(n,seed)
    native=w.val.clone()
    roles=w.role.clone()
    w.role.fill_(1);w.val.zero_()
    idx=torch.arange(n,device=M.DEV)
    neg=(idx%4>=2)
    flip=(idx%2==1)
    when=torch.tensor(np.random.default_rng(seed+9).integers(96,145,n),device=M.DEV)
    w.store.fill_(.5+144*w.drain)
    policy=Interface(n,mode)
    g=Learner(n,'learned')
    h=torch.zeros(n,128,device=M.DEV)
    r=h[:,0]
    last=h[:,:9]
    hist=[]
    for t in range(528):
        if t==144:
            assert not w.meals.any() and not w.harms.any() and (g.level==0).all()
            w.val=native;w.role=roles
        body=w.body().clone()
        body[:,0]*=1-2*neg.float()
        x=M.sense9(w.picture(),r,w.store,last,body)
        h=net.cell(x,h)
        a=g.score(x,M.logits9(net,h,x)).argmax(1)
        cmd=policy.command(x,a)
        actual=flip&(t>=when)
        hist.append(torch.stack([a,cmd,policy.flip,actual,w.alive,w.meals,policy.count],1))
        last=torch.nn.functional.one_hot(a,9).float()*w.alive[:,None]
        r=10*w.step(swap(cmd,actual))[0]
    w.pool.shutdown()
    end=torch.stack([w.alive,w.meals,w.harms,when,neg,flip],1).cpu().numpy()
    np.savez_compressed(dst/f'stream{seed}_{mode}.npz',end=end,hist=torch.stack(hist,1).cpu().numpy().astype('int16'))
    print(seed,mode,end[:,:3].sum(0),flush=True)
if __name__=='__main__':
    verify()
    net=next(models())[2]
    for mode in (sys.argv[2:] or ['none','self','constant','other','slow']):test(net,int(sys.argv[1]),mode)
