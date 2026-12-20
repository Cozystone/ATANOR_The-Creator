from omit_core import *
from collections import deque
@torch.no_grad()
def run(net,seed,mode,n=512):
    w=World(n,seed);g=Learner(n,'learned')
    c=Doubt(net,n,'loopflat',4.)
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device)
    past=deque([h]*8,maxlen=8);mem=deque(maxlen=80)
    log=[];freq=torch.zeros_like(last);fail=freq.clone()
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        j=torch.cat([h[:,None].expand(-1,9,-1),eye.expand(n,-1,-1)],2)
        z=net.pre(j)[:,:,480]+c.predict(h)
        a=g.score(x,z).argmax(1)
        al=w.alive.clone();store=w.store.clone()
        u=torch.nn.functional.normalize(h-past[0],dim=1);past.append(h)
        q=torch.zeros_like(last[:,:2]);b=q
        if len(mem)>16:
            records=list(mem)[:-16]
            v=torch.stack([e[0] for e in records],1)
            same=torch.stack([e[1] for e in records],1)==a[:,None]
            labels=torch.stack([e[2] for e in records],1)
            weights=torch.exp(5*((v*u[:,None]).sum(2)-1))*same
            b=(same[:,:,None]*labels).sum(1)/same.sum(1,True).clamp_min(1)
            q=((weights[:,:,None]*labels).sum(1)+b)/(weights.sum(1,True)+1)
        last=eye[a]*al[:,None]
        r=10*w.step(a)[0]
        mem.append((u,a,torch.zeros_like(q),q if mode!='reverse' else q.flip(1)))
        for k,rec in enumerate(reversed(mem)):
            if k>=16:break
            rec[2][:,1].masked_fill_(r>0,1)
            if k<4:rec[2][:,0].masked_fill_(r>0,1)
        fail*=.85
        if t>=3:
            _,act,y,forecast=mem[-4]
            fail+=eye[act]*(forecast[:,:1]-y[:,:1]).clamp_min(0)
        freq.lerp_(eye[a],.06)
        direction=c.j/c.j.square().sum(1,keepdim=True).clamp_min(.05)*freq[:,None].pow(4)
        if mode!='flat':
            factor=(1+fail.clamp_max(1)-eye[a]*mem[-1][3][:,1:]).clamp(0,2)
            direction*=factor[:,None]
        c.p.lerp_(c.W-4.*direction,.15)
        log.append(torch.stack([al,a,store,r,w.meals,w.harms,*q.unbind(1),*b.unbind(1)],1))
    w.pool.shutdown()
    y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    print(seed,mode,y.sum(0),flush=True)
    np.savez_compressed(dst/f'due_{seed}_{mode}.npz',y=y,log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in map(int,sys.argv[1:]):
        for m in ('flat','due','reverse'):run(net,seed,m)
