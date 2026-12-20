from grow9_seq import *
from resume601 import cache
import torch.nn.functional as F
work=cache/'pair10'
work.mkdir(exist_ok=True)

class Body(Native):
    def reset(s):
        super().reset()
        s.acc=s.h.new_zeros(len(s.h),2)
        s.beta=s.h.new_zeros(8)
        s.block=s.record=False
    def act(s,x):
        s.token,s.valid=anchor(x)
        s.p=s.genes.origin+s.trace
        terms=[]
        for k,key in enumerate(s.keys.unbind(1)):
            v=s.val[:,k]
            a,b=s.acc.tanh().unbind(1)
            t=(s.age[:,k]/48).tanh()
            p=v.sign()
            f=torch.stack([a,b,p*a,p*b,t*a,t*b,p*t*a,p*t*b],1)
            dw=s.genes.write(desc(x,key),v,s.age[:,k])
            s.p=s.p+dw*torch.exp((f@s.beta).clamp(-2,2))[:,None,None]
            terms.append((f,dw))
        out=Core.act(s,x)
        if s.record:
            net=s.net
            ha=torch.cat([s.h[:,None].expand(-1,9,-1),s.eye.expand(len(x),-1,-1)],2)
            near=net.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
            unit=((net.far[0].bias+s.h@net.far[0].weight[:,:128].T)[:,:,None]+s.p).tanh()
            lg=near+(unit*net.far[2].weight[:,:,None]).sum(1)
            jac=sum((dw*s.j).sum(1)[:,:,None]*f[:,None,:] for f,dw in terms)
            s.row=torch.cat([lg,jac.flatten(1)],1)
        return out
    def observe(s,a,al,change):
        old=s.keys,s.val,s.age
        super().observe(a,al,change)
        if s.block:
            s.keys,s.val,age=old;s.age=age+1
        s.acc+=torch.stack([change.abs(),change],1)

def clone(c,mode):
    b=Body(c.net,len(c.h),c.genes,'on')
    for k,v in vars(c).items():
        if torch.is_tensor(v) and (mode!='all' or k=='beta'):setattr(b,k,v.clone())
    if mode=='memory':
        b.keys.zero_();b.val.zero_();b.age.zero_()
    b.block=mode=='block'
    return b

def change(w,law,seed):
    rng=torch.Generator(device=M.DEV).manual_seed(seed)
    if law=='order':
        w.map=(w.map+torch.randint(1,3,w.map.shape,device=M.DEV,generator=rng))%3
    else:
        w.role=(w.role+torch.randint(1,3,(w.n,1),device=M.DEV,generator=rng))%3
        w.val=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)[w.role]
        w.food=w.role.argmin(1).cpu().numpy()

def section(w,c,length):
    rows=[];log=[]
    for t in range(length):
        a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
        al=w.alive.clone()
        dr,hit,_=w.step(a)
        c.observe(a,al,dr)
        if c.record:rows.append(safe(c.row,al))
        log.append(torch.stack([W.O.whole(w.store),w.alive,al,(hit>=0)&al,(dr>0)&al,(dr<-.015)&(hit>=0)&al],1))
    return torch.stack(log,1),torch.stack(rows,1) if rows else None

def safe(row,al):return row*al[:,None]

@torch.no_grad()
def roll(tag,k,law='color'):
    train=tag=='train'
    n=256 if train else 512
    seed=10001000+k if train else 10002000+(law=='order')
    net,g=make()
    c=Body(net,n,g,'on')
    if tag=='new':c.beta.copy_(torch.tensor(json.loads((dst/'pair10_lock.json').read_text())['beta']))
    w=room(n,seed,law)
    logs=[];features=[]
    try:
        section(w,c,[64,85,107,128][k] if train else 96)
        for j in range(3):
            change(w,law,seed+200+j*10)
            w.store=w.alive.float()*.5
            other,_=section(fork(w),clone(c,'block'),96)
            c.record=train
            live,data=section(w,c,96)
            logs.append(torch.stack([live,other]))
            if train:features.append(data.cpu())
            print(tag,k,law,j,live[:,:,0].mean().item(),other[:,:,0].mean().item(),flush=True)
    finally:w.pool.shutdown()
    y=torch.stack(logs).cpu()
    if train:torch.save((y,torch.stack(features)),work/f'{k}.pt')
    else:np.savez_compressed(dst/f'pair10_{tag}_{law}.npz',log=y.numpy())

if __name__=='__main__':roll(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
