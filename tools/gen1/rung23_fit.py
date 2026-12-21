"""Fixed writer. Fit only a low-rank read into the native far weights."""
from rung23_collect import *
from torch import nn
class Read(nn.Module):
    def __init__(self,null=False):
        super().__init__()
        self.null=null
        self.key=nn.Linear(16,32,bias=False)
        self.trace=nn.Linear(64,32,bias=False)
        self.out=nn.Linear(32,576,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self,q,s):
        v=s.flatten(1)
        if self.null:v=torch.ones_like(v)
        y=self.key(F.normalize(q))*self.trace(F.normalize(v))
        return self.out(16*y).view(-1,64,9)
@torch.no_grad()
def data(seed):
    net,_=parent('home12')
    rows=[]
    for b in range(4):
        z,u=torch.load(directory(1,seed)/f'{b}.pt',map_location='cpu',weights_only=True)
        for v,t in zip(z.split(16),u.split(16)):
            v=v.to(M.DEV).float();t=t.to(M.DEV)
            for sign in (0,1):
                i,j=torch.where((t[:,:-1,2]>0)&(v[:,:-1,790+sign]!=0))
                w=v[i,j]
                k=w[:,784+3*sign:787+3*sign]
                d=desc(w[:,794:],k)
                e=desc(v[i,j+1,794:],k)
                h=w[:,:128]
                ha=torch.cat([h[:,None].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(len(h),-1,-1)],2)
                near=net.fore(ha,w[:,None,794:].expand(-1,9,-1))[:,:,480]
                a=torch.cat([h,near,t[i,j,:2],d,e,w[:,790+sign,None],w[:,792+sign,None],w[:,128:784]],1)
                rows.append(a[d[:,1]>0].cpu())
    return torch.cat(rows).to(M.DEV)
def train(seed):
    net,_=parent('home12');net.requires_grad_(False)
    a=data(seed)
    q=vital5_smooth.regress(a,2)
    assert torch.isfinite(q).all()
    for null in (False,True):
        torch.manual_seed(23300+seed)
        r=Read(null).to(M.DEV);opt=torch.optim.Adam(r.parameters(),lr=.003)
        for step in range(4000):
            i=torch.randint(len(a),(1024,),device=M.DEV)
            x=a[i];v=q[i]
            dw=r(x[:,147:163],x[:,163:227])
            z=F.linear(x[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]
            scores=x[:,128:137]+((z+x[:,227:].reshape(-1,64,9)+dw).tanh()*net.far[2].weight[:,:,None]).sum(1)
            best=v.argmax(1)
            margin=scores.masked_fill(F.one_hot(best,9).bool(),-1e5).amax(1)-scores.gather(1,best[:,None]).flatten()
            loss=(F.relu(margin+.12)*(v.amax(1)>v.amin(1))).mean()+.07*dw.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        print(seed,null,len(a),float(loss),flush=True)
        torch.save(r.state_dict(),dst/f'rung23_read{seed}_{int(null)}.pt')
if __name__=='__main__':
    for s in (0,1):train(s)
