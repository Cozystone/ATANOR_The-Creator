from core_select import *
@torch.no_grad()
def longlife(net,mode):
    n=256
    w=World(n,9940100);g=Learner(n,'learned')
    eye=torch.eye(9,device=M.DEV);h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    b=Batch([dict(net.named_parameters())]*n)
    out=[];events=torch.zeros_like(r);steps=events.clone()
    for k in range(40):
        H=h.clone();batch=[]
        for t in range(96):
            x=M.sense9(w.picture(),r,w.store,last,w.body())
            h=b.cell(x,h);p,f=b.pred(h,eye.expand(n,-1,-1))
            a=g.score(x,p[:,:,480]+f).argmax(1)
            al=w.alive.clone();last=eye[a]*al[:,None]
            r=10*w.step(a)[0]
            steps+=al;events+=(r.abs()>.35)&al
            batch.append((x,a,r,al))
        row=torch.stack([w.alive,w.meals,w.harms,events,steps],1).cpu().numpy()
        out.append(row)
        if k%4==3:print(mode,k+1,row.sum(0),flush=True)
        if not w.alive.any():break
        if mode=='all' and k<39:
            ix=w.alive.nonzero().flatten()
            sub=copy.copy(b);sub.p={key:v[ix] for key,v in b.p.items()}
            X,A,R,al=[torch.stack(v,1) for v in zip(*batch)]
            update(sub,X[ix],A[ix],R[ix],H[ix],net,mode,.00006)
            for key,v in sub.p.items():b.p[key][ix]=v
    w.pool.shutdown()
    np.save(dst/f'judge_long_{mode}.npy',np.stack(out+[out[-1]]*(40-len(out))))
if __name__=='__main__':
    verify();net=next(models())[2]
    for m in sys.argv[1:]:longlife(net,m)
