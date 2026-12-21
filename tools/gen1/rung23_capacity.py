"""Isolated capacity test. Supervised weights never leave this process."""
from rung23_eval import *
@torch.no_grad()
def sample(x,drain,r=None):
    logs=[]
    class C(Slots):
        def act(s,x):
            s.reader=r
            a=super().act(x)
            if s.tick==34:
                m=s.net
                ha=torch.cat([s.h[:,None].expand(-1,9,-1),s.eye.expand(len(x),-1,-1)],2)
                near=m.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
                z=(m.far[0].bias+s.h@m.far[0].weight[:,:128].T)[:,:,None]+s.p
                logs.append((near,z))
            return a
    q,S,a,y=scene_log(C,x,drain,'color')
    return q,S,a,y,*[torch.cat(t) for t in zip(*logs)]
def get(name,n):
    d=torch.load(cache/name,weights_only=True,map_location=M.DEV)
    if name=='rung23_b.pt':d=d[:9]
    x=torch.cat([i for i,_ in d])[:n]
    assert len(x)==n and all(float(t)==float(d[0][1]) for _,t in d)
    return x,d[0][1]
def run():
    train=get('rung23_b.pt',2048)
    test=get('rung23_b_test24.pt',2048)
    q,S,a,y,near,z=sample(*train)
    net,_=parent('home12')
    w=net.far[2].weight.detach()[:,:,None]
    def score(n,b):return n+(b.tanh()*w).sum(1)
    for seed in (24011,24012):
        torch.manual_seed(seed)
        r=Read().to(M.DEV)
        opt=torch.optim.Adam(r.parameters(),lr=.003)
        for step in range(4000):
            i=torch.randint(len(q),(1024,),device=M.DEV)
            dw=r(q[i],S[i])
            p=score(near[i],z[i]+dw)
            margin=p[:,4]-torch.cat([p[:,:4],p[:,5:]],1).amax(1)
            loss=F.softplus(-10*(2*y[i].float()-1)*margin).mean()+.0001*dw.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for tag,inputs in [('train',train),('test',test)]:
                u,v,a0,t,n,b=sample(*inputs)
                k,l,act,yy,nn0,bb=sample(*inputs,r)
                assert torch.equal(k,u) and torch.equal(l,v) and torch.equal(t,yy)
                own=score(nn0,bb)
                assert torch.equal(act,own.argmax(1))
                d=r(k,l);other=r(k,l.roll(1,0))
                swap=score(nn0,bb+(other-d));top=own.topk(2).values
                out=torch.stack([l.abs().sum((1,2))>0,(l-l.roll(1,0)).abs().mean((1,2)),(d-other).abs().mean((1,2)),(own-swap).abs().amax(1),top[:,0]-top[:,1],act!=swap.argmax(1),(act==4)==t.bool(),(swap.argmax(1)==4)==t.bool(),(a0==4)==t.bool(),(n-nn0).abs().amax(1)],1).cpu().numpy()
                print(seed,tag,out.mean(0),flush=True)
                np.savez_compressed(dst/f'rung23_capacity_{seed}_{tag}.npz',rows=out.reshape(4,-1,10))
if __name__=='__main__':run()
