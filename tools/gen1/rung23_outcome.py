"""Second read target. All live actions eligible, no color labels or inferred motor rankings."""
from rung23_eval import *
def fit(seed):
    net,_=parent('home12');net.requires_grad_(False)
    rows=[]
    for b in range(4):
        z,u=torch.load(directory(1,seed)/f'{b}.pt',map_location='cpu',weights_only=True)
        rows.append(torch.cat([z[:,:,:784].float(),u[:,:,:2]],2)[u[:,:,2]>0])
    a=torch.cat(rows).to(M.DEV)
    for null in (False,True):
        torch.manual_seed(23300+seed)
        r=Read(null).to(M.DEV);opt=torch.optim.Adam(r.parameters(),lr=.003)
        for step in range(4000):
            x=a[torch.randint(len(a),(1024,),device=M.DEV)]
            dw=r(x[:,128:144],x[:,144:208])
            z=F.linear(x[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+x[:,208:784].reshape(-1,64,9)
            shift=(((z+dw).tanh()-z.tanh())*net.far[2].weight[:,:,None]).sum(1)
            y=x[:,785].clamp(-1,1)
            loss=(shift.gather(1,x[:,784,None].long()).flatten()-y).square().mean()+.07*dw.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        print(seed,null,len(a),float(loss.detach()),flush=True)
        torch.save(r.state_dict(),dst/f'rung23_read{seed+2}_{int(null)}.pt')
if __name__=='__main__':
    for i in range(2):fit(i)
