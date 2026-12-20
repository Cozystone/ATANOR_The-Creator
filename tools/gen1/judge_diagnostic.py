from judge_actor import *
@torch.no_grad()
def features(net,seed):
    def read(m):return np.load(dst/f'judge_{seed}_{m}.npz')
    base,first=read('fixed_0.0'),read('fittestfirst_0.001')
    y=first['end'][:,0]-base['end'][:,0]
    a0=base['log'][:,:,1];a1=first['log'][:,:,1]
    changed=(a0!=a1)&(base['log'][:,:,0]>0)
    mask=changed.any(1)
    when=np.where(mask,changed.argmax(1),999)
    n=len(y);w=World(n,seed);g=Learner(n,'learned')
    eye=torch.eye(9,device=M.DEV);h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    data=[];indices=[]
    pl=Plastic(net,n,'fittest',.001)
    count=r.clone()
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        j=torch.cat([h[:,None].expand(-1,9,-1),eye.expand(n,-1,-1)],2)
        p=net.pre(j)[:,:,480]
        native=p+net.far(j).squeeze(2)
        pl.f=p+pl.scores(h)
        s=g.score(x,native)
        a=s.argmax(1)
        ix=np.flatnonzero(when==t)
        if len(ix):
            assert np.array_equal(a[ix].cpu().numpy(),a0[ix,t])
            v=torch.cat([eye[a[ix]],eye[torch.as_tensor(a1[ix,t],device=h.device).long()],s[ix],pl.f[ix]-native[ix],x[ix,480:],count[ix,None],torch.full_like(count[ix,None],t),h[ix],x[ix,:480]],1)
            data.append(v.cpu().numpy());indices.extend(ix)
        last=eye[a]*w.alive[:,None]
        r=10*w.step(a)[0];count+=(r.abs()>.35)
        pl.learn(a,r,s,w.alive)
    w.pool.shutdown()
    np.savez(dst/f'judge_diagnostic{seed}.npz',x=np.concatenate(data),y=y[indices])
    print(seed,len(indices),flush=True)
def readout():
    D=[np.load(dst/f'judge_diagnostic{k}.npz') for k in range(9940300,9940304)]
    for end in (55,183,663):
        X=np.concatenate([d['x'] for d in D])[:,:end].astype(float)
        y=np.concatenate([d['y'] for d in D]);n=sum(len(d['y']) for d in D[:2])
        Z=(X-X[:n].mean(0))/X[:n].std(0).clip(.001)
        score=Z[n:]@np.linalg.solve(Z[:n].T@Z[:n]+100*np.eye(end),Z[:n].T@y[:n])
        m=score>0
        d=y[n:]*m
        print(end,n,len(m),m.sum(),int((d>0).sum()),int((d<0).sum()),'all',y[n:].sum(),'eligible',np.count_nonzero(y[n:]),'accuracy',((score*y[n:])>0).sum())
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(9940300,9940304):features(net,seed)
    readout()
