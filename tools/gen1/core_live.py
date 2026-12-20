from core_ladder import *
def warm(net):
    # Estimate both histories from disjoint ordinary trajectories, keep u600 weights.
    D=data(net,False,9826100)
    m=copy.deepcopy(net).cpu()
    opt=M.optim(m)
    for i in range(0,N,8):
        m.load_state_dict(net.state_dict())
        M.grow_step(m,opt,{k:v[:128,i:i+8] for k,v in D.items()})
    return opt.state_dict(),m.opt_far.state_dict()
def run(net,mode,seed,n=128):
    w=World(n,seed);g=Learner(n,'learned')
    eye=torch.eye(9,device=M.DEV);h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    b=Batch([dict(net.named_parameters())]*n)
    states={}
    batch=[]
    stats=[]
    for t in range(384):
        with torch.no_grad():
            x=M.sense9(w.picture(),r,w.store,last,w.body())
            h=b.cell(x,h);p,f=b.pred(h,eye.expand(n,-1,-1))
            a=g.score(x,p[:,:,480]+f).argmax(1)
            al=w.alive.clone();last=eye[a]*al[:,None]
            r=10*w.step(a)[0]
            batch.append((x,a,r,al))
        if (t+1)%128:continue
        y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
        stats.append(y)
        print(mode,t,y.sum(0),flush=True)
        if mode=='fixed' or t==383 or (mode=='once' and t>127):continue
        D=dict(zip(['X','A','F','AL'],[torch.stack(v).cpu() for v in zip(*batch)]))
        batch=[]
        for i in np.flatnonzero(y[:,0]):
            if i not in states:
                m=copy.deepcopy(net).cpu()
                states[i]=(m,M.optim(m,.0001 if mode=='small' else .001))
            m,o=states[i]
            M.grow_step(m,o,{k:v[:,i:i+1] for k,v in D.items()})
            for k,v in m.named_parameters():b.p[k][i].copy_(v.detach())
    w.pool.shutdown()
    return np.stack(stats)
if __name__=='__main__':
    verify();net=next(models())[2]
    if sys.argv[1]=='warm':
        D=data(net,False)
        state=warm(net)
        out={}
        for n in [128,1]:
            y=test(train(net,D,n,warm=state))
            out[str(n)]=y
            print(n,y.sum(0),flush=True)
        np.savez(dst/'core_warm.npz',**out)
    else:
        for mode in sys.argv[1:]:
            np.save(dst/f'core_live_{mode}.npy',run(net,mode,9815100))
