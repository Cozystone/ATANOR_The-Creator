"""Private weight changes. No new inference pathway."""
from core_ladder import *
@torch.enable_grad()
def update(b,X,A,R,H,net,mode,step):
    n=X.size(0);eye=torch.eye(9,device=X.device)
    var=net.var().detach()
    alive=X.new_ones(n)
    frac=[]
    for ix in torch.arange(n,device=X.device).split(32):
        if len(ix)<2 and mode in ("cross","other"):continue
        m=copy.copy(b)
        m.p={k:v[ix].detach().requires_grad_() for k,v in b.p.items() if not k.startswith('prex')}
        params=list(m.p.values())
        h=H[ix]
        hs=[]
        for x in X[ix].unbind(1):
            h=m.cell(x,h);hs.append(h)
        j=torch.cat([torch.stack(hs,1),eye[A[ix]]],2)
        p=m.layer(m.layer(j,'pre.0').tanh(),'pre.2')
        f=m.layer(m.layer(j.detach(),'far.0').tanh(),'far.2').squeeze(2)
        e=(p[:,:-1]-X[ix,1:]).square()/var
        l=(e[:,:,:480].sum(2)+e[:,:,482:491].sum(2))/489+e[:,:,480:482].mean(2)+e[:,:,491:].mean(2)
        ahead=torch.zeros_like(f)
        for t in range(f.size(1)-2,-1,-1):
            ahead[:,t]=M.R.FADE*(R[ix,t+1]+ahead[:,t+1])
        l=l+(f[:,:-1]-ahead[:,:-1]).square()
        left,right=l.chunk(2,1)
        g1=torch.autograd.grad(left.sum(),params,retain_graph=True)
        g2=torch.autograd.grad(right.sum(),params)
        a,c=[torch.cat([v.flatten(1) for v in vs],1) for vs in (g1,g2)]
        strength=(a*c>0)*torch.minimum(a.abs(),c.abs())
        values,ids=strength.topk(strength.size(1)//20)
        mask=torch.zeros_like(a).scatter_(1,ids,(values>0).float())
        if mode in ('agree','cross','shift'):
            mask=(strength>0).float()
        if mode in ('other','cross'):mask=mask.roll(1,0)
        if mode=='shift':mask=mask.roll(9001,1)
        if mode=='all':mask=torch.ones_like(a)
        d=mask*torch.sign(a+c)
        d*=step*d.size(1)**.5/d.norm(dim=1,keepdim=True).clamp_min(1)
        frac.append(mask.mean(1))
        for k,v in zip(m.p,d.split([t[0].numel() for t in params],1)):
            b.p[k][ix]-=v.reshape_as(m.p[k])
    return torch.cat(frac).mean()

@torch.no_grad()
def evaluate(net,seed,n,mode,step):
    w=World(n,seed);g=Learner(n,'learned')
    eye=torch.eye(9,device=M.DEV);h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    b=Batch([dict(net.named_parameters())]*n)
    orig=Batch([dict(net.named_parameters())]*n)
    ref=h.clone()
    out=[]; frac=[]
    for period in range(4):
        H=h.clone();batch=[];errors=[]
        for t in range(96):
            x=M.sense9(w.picture(),r,w.store,last,w.body())
            if t:
                e=torch.stack([(pr-x).square() for pr in (own,fixed)],1)
                errors.append(torch.stack([e[:,:,:480].mean(2),e[:,:,480],e[:,:,491:].mean(2)],2)*w.alive[:,None,None])
            h=b.cell(x,h);p,f=b.pred(h,eye.expand(n,-1,-1))
            a=g.score(x,p[:,:,480]+f).argmax(1)
            ref=orig.cell(x,ref)
            fixed=orig.pred(ref,eye[a,None])[0][:,0]
            own=p[torch.arange(n,device=h.device),a]
            al=w.alive.clone();last=eye[a]*al[:,None]
            r=10*w.step(a)[0]
            batch.append((x,a,r,al))
        X,A,R,al=[torch.stack(v,1) for v in zip(*batch)]
        out.append(torch.cat([torch.stack([w.alive,w.meals,w.harms,al[:,1:].sum(1)],1),torch.stack(errors).sum(0).flatten(1)],1))
        if period<3 and mode!='fixed':
            ix=w.alive.nonzero().flatten()
            if len(ix)>1:
                sub=copy.copy(b);sub.p={k:v[ix] for k,v in b.p.items()}
                frac.append(update(sub,X[ix],A[ix],R[ix],H[ix],net,mode,step))
                for k,v in sub.p.items():b.p[k][ix]=v
    w.pool.shutdown()
    result=torch.stack(out,1).cpu().numpy()
    print(seed,mode,step,result[:,-1,:3].sum(0),result[:,1:,4:].sum((0,1))/result[:,1:,3].sum(),flush=True)
    np.save(dst/f'coretest_{seed}_{mode}_{step}.npy',result)
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for mode in sys.argv[5:]:evaluate(net,seed,int(sys.argv[3]),mode,float(sys.argv[4]))

