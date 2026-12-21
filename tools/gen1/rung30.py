"""Question-time ablations and rank-only diagnostic. No supervised state saved."""
from rung29 import *
from rung23_fit import Read
def fresh():
    return Read(False).to(M.DEV)
def modify(r,q,m):
    return r.out(16*r.key(F.normalize(q))*r.trace(m.flatten(1))).view(-1,64,9)
def build(r,b=False,other=False):
    class Always(prior.actor('K6',b)):
        def __init__(self,*args):
            super().__init__(*args)
            self.threshold=-1.
            self.reader=lambda q,_:modify(r,q,self.bank.read(q,other))
    return Always
@torch.no_grad()
def sample(x,d,r):
    net,g=parent('home12')
    views=x[:,0].clone()
    alt=views.clone()
    alt[:,:480]=views[:,:480].reshape(-1,3,160).roll(1,1).flatten(1)
    n=len(x);al=torch.ones(n,device=M.DEV,dtype=torch.bool)
    import copy
    out=[]
    for flip in range(2):
        c=build(r)(net,n,g,'on')
        for j,z in enumerate([views,alt]):
            a=c.act(z);a.fill_(4);st=z[:,481]
            c.observe(a,al,W.O.whole((st+(W.GAIN if j==flip else -W.HARM)-d).clamp(0,1))-W.O.whole(st))
            for _ in range(16):
                y=z.clone();y[:,:480]=0;y[:,480]=c.r;y[:,482:491]=c.last
                c.observe(c.act(y),al,W.O.whole(st-d)-W.O.whole(st))
        for j,z in enumerate([views,alt]):
            p=copy.copy(c)
            for k,v in vars(c).items():
                if torch.is_tensor(v):setattr(p,k,v.clone())
            p.threshold=float('inf')
            a=p.act(z)
            ha=torch.cat([p.h[:,None].expand(-1,9,-1),p.eye.expand(n,-1,-1)],2)
            near=net.fore(ha,z[:,None].expand(-1,9,-1))[:,:,480].contiguous()
            state=(net.far[0].bias+p.h@net.far[0].weight[:,:128].T)[:,:,None]+p.p
            assert torch.equal(a,score(near,state,net.far[2].weight[:,:,None]).argmax(1))
            out.append((p.q,p.bank.read(p.q),near,state,torch.full_like(a,j==flip)))
    return [torch.cat(v) for v in zip(*out)]
def get(k):
    return torch.load(cache/f'rung{k}_color.pt',map_location=M.DEV,weights_only=True)
def diagnostic():
    train=get(28);test=get(29)
    q,S,n,z,y=sample(*train,fresh())
    w=parent('home12')[0].far[2].weight.detach()[:,:,None]
    results=[]
    for seed in (24011,24012,24013):
        torch.manual_seed(seed);r=fresh()
        opt=torch.optim.Adam(r.parameters(),lr=.003)
        for _ in range(4000):
            i=torch.randint(len(q),(1024,),device=M.DEV)
            change=modify(r,q[i],S[i])
            p=score(n[i],z[i]+change,w)
            margin=p[:,4]-torch.cat([p[:,:4],p[:,5:]],1).amax(1)
            loss=F.softplus(-10*(2*y[i].float()-1)*margin).mean()+.0001*change.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            u,v,a,b,t=sample(*test,r)
            acc=float(((score(a,b+modify(r,u,v),w).argmax(1)==4)==t.bool()).float().mean())
            print(seed,acc,flush=True);results.append(acc)
    (dst/'rung30_capacity.json').write_text(json.dumps(results))
if __name__=='__main__':diagnostic()
