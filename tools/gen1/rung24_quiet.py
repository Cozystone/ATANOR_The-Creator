"""Variant B, independent of A. Same 8k steps plus a penalty on silent live beats."""
from rung23_stable import stable
from rung24_match import *
@torch.no_grad()
def quiet(seed):
    buf=[]
    for rnd in (1,3):
        for j in range(4):
            z,u=torch.load(directory(rnd,seed)/f'{j}.pt',weights_only=True,map_location='cpu')
            # Equal probability uniform sample of non-events, not selected by movement.
            i,h=torch.where((u[:,:,2]>0)&(u[:,:,1].abs()<=.15))
            gen=torch.Generator().manual_seed(24231000+100*seed+10*rnd+j)
            p=torch.randperm(len(h),generator=gen)[:16384]
            buf.append(z[i[p],h[p],:784])
    return torch.cat(buf).to(M.DEV).float()
def train(seed):
    a=stable(seed);b=quiet(seed)
    net,_=parent('home12');net.requires_grad_(False)
    w=net.far[2].weight[:,:,None]
    def offset(x):return F.linear(x[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+x[:,208:784].reshape(-1,64,9)
    z=offset(a);zb=offset(b)
    torch.manual_seed(24070+seed)
    r=Read().to(M.DEV);opt=torch.optim.Adam(r.parameters(),lr=.003)
    pool=torch.multinomial(1+7*a[:,-1],8000*512,replacement=True).view(8000,512)
    for i in pool:
        x=a[i];act=x[:,784].long()
        d=r(x[:,128:144],x[:,144:208])
        p=x[:,786:795]+((z[i]+d).tanh()*w).sum(1)
        margin=p.gather(1,act[:,None]).flatten()-p.masked_fill(F.one_hot(act,9).bool(),-1e5).amax(1)
        loss=F.softplus(-10*x[:,785].sign()*margin).mean()+.07*d.square().mean()
        j=torch.randint(len(b),(512,),device=M.DEV)
        y=b[j];v=zb[j]
        change=(((v+r(y[:,128:144],y[:,144:208])).tanh()-v.tanh())*w).sum(1)
        loss=loss+(10*change).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    torch.save(r.state_dict(),dst/f'rung24_B{seed+6}.pt')
    print(seed,float(loss.detach()),flush=True)
if __name__=='__main__':
    for i in (0,1):train(i)
