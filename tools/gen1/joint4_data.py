"""Offline descriptors of deterministic transitions. Only the current life's felt changes may write synapses."""
from rear2 import *
from resume601 import cache
import torch.nn.functional as F
def retinal(x):
    p=x[:,:480].reshape(-1,3,160).transpose(1,2)
    a=x[:,491,None]*1.571-(torch.arange(160,device=x.device)%16-7.5)*.085
    raw=p.amax(2)
    mask=(raw>.68)&(torch.arange(160,device=x.device)[None]>=48)
    return F.normalize(p,dim=2),a,raw,mask
def anchor(x):
    p,a,raw,m=retinal(x)
    k=(raw-.35*a.abs()-2*(~m)).argmax(1)
    i=torch.arange(len(k),device=k.device)
    return p[i,k],m[i,k]&(a[i,k].abs()<.42)
def desc(x,key):
    p,a,_,m=retinal(x)
    sim=(p*key[:,None]).sum(2)
    hit=(sim>.996)&m
    count=hit.sum(1)
    return torch.stack([(a*hit).sum(1)/count.clamp_min(1),count.float(),(sim*m).amax(1)],1)
def data():
    result=[]
    for seed in range(9990000,9990004):
        z=torch.load(cache/f'joint4_{seed}.pt',weights_only=True,map_location=M.DEV)
        for batch in z.split(32):
            n,t,_=batch.shape
            x=batch.reshape(-1,637)
            key,ok=anchor(x)
            for sign in (1,-1):
                ix=torch.arange(t,device=x.device).expand(n,t)
                credit=ok.reshape(n,t)&(batch[:,:,635]*sign>.15)
                last=(credit*(ix+1)).cummax(1).values
                last=F.pad(last[:,:-1],(1,0))
                i,j=torch.where((last>0)&(batch[:,:,636]>0)&(ix<t-1))
                r=i*t+last[i,j]-1
                cur=batch[i,j];a=desc(cur,key[r]);b=desc(batch[i,j+1],key[r])
                v=(a[:,1]>0)
                pack=torch.cat([cur[:,497:636],a,b,x[r,635,None],(j-last[i,j]+1)[:,None]],1)
                result.append(pack[v].cpu())
    u=torch.cat(result)
    torch.save(u,cache/'joint4_data.pt')
    print(u.shape)
    for a in range(9):
        k=u[(u[:,137]==a)&(u[:,140]>=2)&(u[:,143]>=2)]
        print(a,len(k),float((k[:,139]-k[:,142]).median()),float((k[:,139]-k[:,142]).mean()),float((k[:,143]-k[:,140]).mean()),float((k[:,138].abs()>.15).float().mean()))
if __name__=='__main__':data()
