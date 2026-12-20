"""Discover sensory groups by coincident change, and relevance by within-life recurrence."""
from rear2 import *
from resume601 import cache
import torch.nn.functional as F
work=cache/'raw6'
work.mkdir(exist_ok=True)
def records(k):
    return torch.load(cache/f'joint4_{9990000+k}.pt',weights_only=True,map_location=M.DEV)
def tokens(x,g):
    p=x[:,g['idx']]
    n=F.normalize(p,dim=2)
    valid=(n@g['common'].T).amax(2)<.993
    return n,valid&(p.norm(dim=2)>.01)
def encode(x,g):
    p,v=tokens(x,g)
    j=(g['rel'][None,:]*v).argmax(1)
    i=torch.arange(len(x),device=x.device)
    return p[i,j],v[i,j]&(g['rel'][j]>.05),p,v
def match(p,v,key):
    return (((p*key[:,None]).sum(2)>.996)&v).float()
def groups(z):
    d=z[:,:,:497].diff(dim=1).abs().reshape(-1,497)
    c=torch.corrcoef((d>.03).float().T).nan_to_num()
    idx=c.topk(3).indices.sort(1).values.unique(dim=0)
    x=z[:,:,0:497].reshape(-1,497)[::47]
    p=F.normalize(x[:,idx],dim=2).flatten(0,1)
    u,count=(p*40).round().unique(dim=0,return_counts=True)
    common=F.normalize(u[count>len(p)*.01],dim=1)
    g=dict(idx=idx,common=common)
    print('groups',idx.shape,common.shape)
    same=[];other=[]
    for s in (1,-1):
        i,t=torch.where((z[:,:,635]*s>.15)&(z[:,:,636]>0))
        a,b=tokens(z[i,t,:497],g)
        sim=torch.bmm(a,a.roll(1,0).transpose(1,2))
        def found(delta):
            return (((a@a.roll(delta,0).transpose(1,2))>.996)&b.roll(delta,0)[:,None]&b[:,:,None]).any(2).float()
        same.append(found(1)[i==i.roll(1)])
        other.append(found(len(i)//2))
    rel=torch.cat(same).mean(0)-torch.cat(other).mean(0)
    g['rel']=rel
    print('relevance',rel.max(),(rel>.05).sum(),idx[rel.topk(6).indices])
    return g
def make():
    g=groups(records(0))
    batches=[]
    for seed in range(4):
        z=records(seed)
        for b in z.split(16):
            n,t,_=b.shape
            key,ok,p,v=encode(b.reshape(-1,637)[:,:497],g)
            for sign in (1,-1):
                ix=torch.arange(t,device=M.DEV).expand(n,t)
                k=(b[:,:,635]*sign>.15)&ok.view(n,t)
                last=F.pad(((ix+1)*k).cummax(1).values[:,:-1],(1,0))
                i,j=torch.where((last>0)&(b[:,:,636]>0)&(ix<t-1))
                r=i*t+last[i,j]-1
                f=i*t+j
                x=match(p[f],v[f],key[r]);y=match(p[f+1],v[f+1],key[r])
                use=x.any(1)
                row=torch.cat([b[i,j,497:636],b.view(-1,637)[r,635,None],(j-last[i,j]+1)[:,None],x,y],1)
                batches.append(row[use].cpu())
        del z
    u=torch.cat(batches).to(M.DEV)
    x,y=u[:,141:].chunk(2,1)
    ids=u[:,137].long()
    ok=(y.sum(1)>0)&(x.sum(1)>0)
    # Slow discriminant: strongest reproducible change associated with action, without sensor coordinates.
    d=(F.normalize(y,p=1)-F.normalize(x,p=1))[ok]
    h=F.one_hot(ids[ok],9).float()
    h=h-h.mean(0)
    gram=d.T@d+torch.eye(d.shape[1],device=M.DEV)*.2
    B=torch.linalg.solve(gram,d.T@h)
    _,vec=torch.linalg.eigh(h.T@d@B)
    a=B@vec[:,-1]
    f=F.normalize(x,p=1)@a
    a=a*.35/f.std()
    g['axis']=a
    print('records',u.shape,'axis',a.min(),a.max())
    for i in range(9):
        print(i,(d@a)[ids[ok]==i].median().item())
    torch.save(g,work/'sense.pt');torch.save(u.cpu(),work/'raw.pt')
if __name__=='__main__':make()
