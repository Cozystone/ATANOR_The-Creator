import torch
class Discover:
    def __init__(s,n,mode):
        s.x=[];s.a=[];s.mode=mode

    def sent(s,p):
        s.a.append(p)
        s.a=s.a[-144:]

    def fit(s):
        x=torch.stack(s.x,1)[:,32:]
        a=torch.stack(s.a,1)[:,32:]
        if s.mode=='sham':a=a.roll(7,1)
        eye=torch.eye(9,device=x.device)
        s.ids=torch.arange(len(x),device=x.device)
        s.id=eye.argmax(1).expand(len(x),-1)
        s.perm=s.id.clone()
        s.votes=eye.expand(len(x),-1,-1).clone()*.45
        s.prev=a[:,-1];s.old=a[:,-2]
        out=[]
        for z,u in zip(x.split(16),eye[a].split(16)):
            v=z.diff(dim=1)
            scale=v.square().mean(1).sqrt().clamp_min(1e-5)
            v=v/scale[:,None]
            mean=z.mean(1);std=z.std(1).clamp_min(1e-5)
            y=v[:,3:].transpose(1,2)
            lag=torch.stack([v[:,2:-1],v[:,1:-2],v[:,:-3],(z[:,3:-1]-mean[:,None])/std[:,None]],3).transpose(1,2)
            acts=torch.cat([u[:,3:],u[:,2:-1],u[:,:-3]],2)
            f=torch.cat([acts[:,None].expand(-1,z.size(2),-1,-1),lag],3)
            def solve(h,t):
                gram=h.mT@h
                gram.diagonal(dim1=-2,dim2=-1).add_(.01)
                return torch.linalg.solve_ex(gram,h.mT@t.unsqueeze(-1))[0].squeeze(-1)
            w=solve(f,y)
            tr=solve(f[:,:,:-24],y[:,:,:-24])
            err=(y-(f*w[:,:,None]).sum(-1)).square().mean(2)
            test=(y[:,:,-24:]-(f[:,:,-24:]*tr[:,:,None]).sum(-1)).square().mean(2)
            common=u.sum(1).topk(3).indices
            signal=w.gather(2,common[:,None].expand(-1,z.size(2),-1))
            impact=signal.var(2)*(u.sum(1).topk(3).values[:,None,2]/10).clamp_max(1)
            rank=impact/(err+test+.015)
            pick=rank.argmax(1)
            i=torch.arange(len(z),device=z.device)
            out.append(tuple(t[i,pick] for t in (w,scale,mean,std,err,test,rank))+(pick,u.sum(1)))
        s.w,s.scale,s.mean,s.std,e,t,s.rank,s.feature,s.count=[torch.cat(l) for l in zip(*out)]
        s.tol=.09+2*e.sqrt()
        s.use=(s.rank>2)&(e<.2)&(t<.4)
        s.x=s.x[-4:]

    def route(s,x):
        s.x.append(x)
        if len(s.x)==145:s.fit()
        elif not hasattr(s,'w'):return torch.arange(9,device=x.device).expand(len(x),-1)
        else:
            i=s.ids
            z=torch.stack([k[i,s.feature] for k in s.x],1)
            v=z.diff(dim=1)/s.scale[:,None]
            lag=torch.cat([v[:,:3].flip(1),((z[:,3]-s.mean)/s.std)[:,None]],1)
            obs=v[:,3]-(lag*s.w[:,27:]).sum(1)-s.w[i,9+s.prev]-s.w[i,18+s.old]
            dist=(obs[:,None]-s.w[:,:9]).abs().masked_fill(s.count<1,1e4)
            p=s.a[-1]
            expected=s.perm[i,p]
            best=dist.min(1).values
            match=dist<=(best+s.tol)[:,None]
            valid=s.use&(best<s.tol)&(s.count[i,p]>=2)
            actual=torch.where(valid&~match[i,expected],(dist-.0001*s.count).argmin(1),expected)
            s.old,s.prev=s.prev,actual
            s.votes[i,p]=torch.where(valid[:,None],s.votes[i,p]*.42+match.float(),s.votes[i,p])
            value=s.votes.gather(2,s.perm[:,None].expand(-1,9,-1))
            d=value.diagonal(dim1=1,dim2=2)
            gain=value+value.mT-d[:,:,None]-d[:,None,:]
            score,k=gain.flatten(1).max(1)
            j=k//9;l=k%9
            swap=s.perm.clone()
            swap[i,j]=s.perm[i,l];swap[i,l]=s.perm[i,j]
            s.perm=torch.where((score>.78)[:,None],swap,s.perm)
            s.x=s.x[-4:]
        return s.perm.argsort(1)


