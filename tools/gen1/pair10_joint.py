from pair10 import *
from joint4 import Synapses

class Real(Native):
    def reset(s):
        super().reset()
        s.block=False
    def observe(s,a,al,change):
        old=s.keys,s.val,s.age
        super().observe(a,al,change)
        if s.block:
            s.keys,s.val,age=old;s.age=age+1

def twin(c,mode):
    b=Real(c.net,len(c.h),c.genes,'on')
    if mode!='all':
        for k,v in vars(c).items():
            if torch.is_tensor(v):setattr(b,k,v.clone())
    if mode=='memory':
        b.keys.zero_();b.val.zero_();b.age.zero_()
    b.block=mode=='block'
    return b

def play(w,c,n,protected=False,record=False):
    rows=[];logs=[]
    for t in range(n):
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        a=c.act(x)
        al=w.alive.clone()
        if record:
            d=torch.cat([desc(x,key) for key in c.keys.unbind(1)],1)
            ha=torch.cat([c.h[:,None].expand(-1,9,-1),c.eye.expand(len(x),-1,-1)],2)
            near=c.net.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
            rows.append(torch.cat([c.h,near,d,c.val,c.age,c.trace.flatten(1)],1).half())
        dr,hit,_=w.step(a)
        c.observe(a,al,dr)
        logs.append(torch.stack([W.O.whole(w.store),w.alive,al,(hit>=0)&al,(w.role.gather(1,hit.clamp_min(0)[:,None])[:,0]==0)&(hit>=0)&al,(w.role.gather(1,hit.clamp_min(0)[:,None])[:,0]==2)&(hit>=0)&al],1))
        if protected:w.store.clamp_min_(.5)
    return torch.stack(logs,1).cpu(),torch.stack(rows,1).cpu() if record else None

@torch.no_grad()
def collect(tag,k,law):
    train=tag=='train'
    n=256 if train else 512
    seed=10011000+k if train else 10012000+(law=='order')
    net,g=make()
    if tag=='new':g=model(net,dst/'pair10.pt')
    c=Real(net,n,g,'on')
    w=room(n,seed,law)
    logs=[]
    try:
        play(w,c,[64,85,107,128][k] if train else 96,True)
        for j in range(3 if train else 7):
            change(w,law,seed+200+j*10)
            qs=[]
            for mode in ('carry','block'):
                y,data=play(fork(w),twin(c,mode),96,record=train)
                if train:torch.save(data,work/f'joint{k}_{j}_{mode}.pt')
                qs.append(y)
            logs.append(torch.stack(qs))
            print(tag,k,law,j,[round(float(z[:,:,0].mean()),4) for z in qs],flush=True)
            if j!=(2 if train else 6):play(w,c,96,True)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'pair10_{tag}_{law}_{k}.npz',log=torch.stack(logs).numpy())
if __name__=='__main__':collect(sys.argv[1],int(sys.argv[2]),sys.argv[3])
