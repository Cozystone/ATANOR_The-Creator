"""Only repeat encounters carry extra weight. Value is the current body's own change."""
from rung23_eval import *
@torch.no_grad()
def pack(seed,rounds=(1,3)):
    net,_=parent('home12');rows=[]
    for rnd in rounds:
        for j in range(4):
            z,u=torch.load(directory(rnd,seed)/f'{j}.pt',map_location='cpu',weights_only=True)
            for v,t in zip(z.split(32),u.split(32)):
                v=v.to(M.DEV).float();t=t.to(M.DEV)
                k=F.normalize(v[:,:,128:144],dim=2)
                outcome=(t[:,:,1].abs()>.15)&(t[:,:,2]>0)
                repeated=((k@k.transpose(1,2)).tril(-2)>.98)&outcome[:,None,:]
                i,h=torch.where(outcome)
                x=v[i,h]
                ha=torch.cat([x[:,None,:128].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(len(x),-1,-1)],2)
                near=net.fore(ha,x[:,None,794:].expand(-1,9,-1))[:,:,480]
                rows.append(torch.cat([x[:,:784],t[i,h,:2],near,repeated.any(2)[i,h,None]],1))
    a=torch.cat(rows)
    print(seed,len(a),int(a[:,-1].sum()),torch.bincount(a[:,784].long(),minlength=9),flush=True)
    return a
def train(seed):
    a=pack(seed)
    net,_=parent('home12');net.requires_grad_(False)
    z=F.linear(a[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+a[:,208:784].reshape(-1,64,9)
    weights=1+7*a[:,-1]
    for null in (False,True):
        torch.manual_seed(24070+seed)
        r=Read(null).to(M.DEV);opt=torch.optim.Adam(r.parameters(),lr=.003)
        pool=torch.multinomial(weights,8000*512,replacement=True).view(8000,512)
        for i in pool:
            x=a[i];act=x[:,784].long()
            d=r(x[:,128:144],x[:,144:208])
            p=x[:,786:795]+((z[i]+d).tanh()*net.far[2].weight[:,:,None]).sum(1)
            margin=p.gather(1,act[:,None]).flatten()-p.masked_fill(F.one_hot(act,9).bool(),-1e5).amax(1)
            loss=F.softplus(-10*x[:,785].sign()*margin).mean()+.07*d.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        print(seed,null,float(loss.detach()),flush=True)
        torch.save(r.state_dict(),dst/f'rung23_read{seed+4}_{int(null)}.pt')
if __name__=='__main__':
    for i in (0,1):train(i)
