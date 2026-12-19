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

        s.use=(s.rank>2)&(e<.08)&(t<.15)
        import itertools
        maps=[list(range(9))]
        for length in (2,3):
            for row in itertools.permutations(range(9),length):
                if row[0]!=min(row):continue
                perm=maps[0].copy()
                for j,k in zip(row,row[1:]+row[:1]):perm[j]=k
                maps.append(perm)
        for a,b,c,d in itertools.combinations(range(9),4):
            for j,k,l in ((b,c,d),(c,b,d),(d,b,c)):
                perm=maps[0].copy()
                perm[a],perm[j],perm[k],perm[l]=j,a,l,k
                maps.append(perm)
        s.maps=torch.tensor(maps,device=x.device)
        s.penalty=((s.maps!=s.maps[0])[None]*(s.count[:,None]<2)).any(2)*1000.+(s.maps!=s.maps[0]).sum(1)*1.25
        s.errors=torch.zeros_like(s.penalty)
        s.rows=s.ids[:,None];s.key=torch.zeros_like(s.ids)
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

            obs=v[:,3]-(lag*s.w[:,27:]).sum(1)
            pred=sum(s.w[s.rows,9*j+s.maps[:,s.a[-1-j]].T] for j in range(3))
            loss=(pred-obs[:,None]).square().clamp_max(3)
            s.errors=s.errors*.96+loss
            cost=s.errors+s.penalty
            k=cost.argmin(1)
            change=s.use&(cost[i,k]+1.2+s.penalty[s.ids,s.key]<cost[i,s.key])
            s.key=torch.where(change,k,s.key)
            s.perm=s.maps[s.key]
            s.x=s.x[-4:]
        return s.perm.argsort(1)

