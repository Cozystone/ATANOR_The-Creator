from joint4_train import *
from rear2 import Core,life as rollout
from assay import TestRoom
import types
class Native(Core):
    def reset(s):
        super().reset()
        s.freq=s.last*0;s.trace=s.elig.clone()
        s.keys=s.h.new_zeros(len(s.h),2,3)
        s.val=s.h.new_zeros(len(s.h),2);s.age=s.val.clone()
        s.p=s.genes.origin.expand(len(s.h),-1,-1).clone()
    def act(s,x):
        s.token,s.valid=anchor(x)
        if s.on=='on':
            d=[desc(x,key) for key in s.keys.unbind(1)]
            shift=sum(s.genes.write(d[k],s.val[:,k],s.age[:,k]) for k in range(2))
            s.p=s.genes.origin+shift+s.trace
        else:s.p=s.genes.origin+s.trace
        return super().act(x)
    def observe(s,a,al,change):
        s.r=10*change;s.last=s.eye[a]*al[:,None]
        if s.on=='off':return
        j=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)
        s.freq.lerp_(s.last,.138303)
        s.trace.lerp_(-2.866478*j*s.freq[:,None].pow(5.158334),.302258)
        if s.on!='on':return
        changed=(s.r.abs()>.15)&s.valid
        mask=changed[:,None]&torch.stack([s.r>0,s.r<0],1)
        s.keys=torch.where(mask[:,:,None],s.token[:,None],s.keys)
        s.val=torch.where(mask,s.r[:,None],s.val)
        s.age=torch.where(mask,0.,s.age+1)
life=torch.no_grad()(types.FunctionType(rollout.__wrapped__.__code__,dict(rollout.__wrapped__.__globals__,Core=Native),argdefs=rollout.__wrapped__.__defaults__))
def model(net,file):
    m=Synapses(net);m.load_state_dict(torch.load(file,weights_only=True,map_location=M.DEV))
    return m.eval()
def run(net,m,arm,seed,n=512,T=384,law='color',transfer=None):
    assert arm in ['on','off','loop']
    w=None if law=='color' else TestRoom(n,seed,law,96 if transfer else 0)
    return life(net,m,arm,seed,n,T,w,96 if transfer=='fresh' else None,law=='color')
if __name__=='__main__':
    from due_order import events
    net=birth()
    for tag in sys.argv[1:]:
        m=model(net,cache/f'joint4_{tag}.pt')
        rows=[]
        for arm in ('off','loop','on'):
            l,y=run(net,m,arm,9990100,n=192)
            i,t,v,r=events(l)
            row=[float(y.mean()),float(l[:,192:,0].mean()),float(r.any(1).mean()),float(((l[:,:,5]==0)&(l[:,:,2]<.3)).sum()/len(l))]
            print(tag,arm,row,flush=True);rows.append(row)
        (dst/f'joint4_score_{tag}.json').write_text(json.dumps(rows))

