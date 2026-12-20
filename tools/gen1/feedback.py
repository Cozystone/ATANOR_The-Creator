from omit_diag import *
from due_order import events,load
def starts(seed):
    l=load('fixed',seed,1)[0]
    i,t,v,reach=events(l)
    first=np.full(len(l),500)
    valid=(l[:,:,3]>0).cumsum(1)[i,t-1]>0
    np.minimum.at(first,i[valid],t[valid])
    return l,first
@torch.no_grad()
def trial(net,seed,mode,arm,film=None):
    l,first=starts(seed)
    n=len(l);w=World(n,seed)
    g=Route(n,'simple') if mode=='manual' else Learner(n,'learned')
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);idx=torch.arange(n,device=h.device)
    start=torch.as_tensor(first,device=h.device)
    old=torch.as_tensor(l,device=h.device)
    tape=[];log=[]
    if mode not in ('manual','fixed'):
        from feedback_parts import instrument
        instrument(g,mode)
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        if arm=='lag':
            tape.append(x[:,:480].clone())
            if len(tape)>4:tape.pop(0)
            x[:,:480]=torch.stack(tape)[(start-t+len(tape)-1).clamp(0,len(tape)-1),idx]
        if arm=='C':x[:,:480]=film[t]
        if arm=='A':tape.append(x[:,:480].clone())
        h=net.cell(x,h)
        a=g.score(x,M.logits9(net,h,x)).argmax(1)
        a=torch.where(t<start,old[:,t,1].long(),a)
        if arm in ('B','C'):a=torch.where(t==start,2+idx%2,a)
        _,d,peer=w._rays(w.pos,w.yaw[:,None]);dist,k=d[:,:,0].min(1)
        al=w.alive.clone()
        reached=al&(dist<=W.REACH)&(dist<peer[:,0])&(w.role[idx,k]==0)
        last=eye[a]*al[:,None]
        dr,hit,_=w.step(a);r=10*dr
        meal=(hit>=0)&(w.role[idx,hit]==0)&al
        log.append(torch.stack([a,reached,meal,al,r],1))
    w.pool.shutdown()
    data=torch.stack(log,1).cpu().numpy()
    mask=np.arange(384)<first[:,None]
    if mode=='fixed' and arm=='A':mask[:]=True
    assert np.array_equal(data[:,:,4][mask],l[:,:,3][mask])
    assert np.array_equal(data[:,:,1][mask],((l[:,:,4]==0)&(l[:,:,0]>0))[mask])
    i=np.flatnonzero(first<384)
    z=data[i[:,None],first[i,None]+np.arange(32)]
    np.savez_compressed(dst/f'feedback_{seed}_{mode}_{arm}.npz',i=i,t=first[i],z=z)
    print(seed,mode,arm,len(i),z[:,:,1:3].max(1).sum(0),flush=True)
    return tape
if __name__=='__main__':
    verify();net=next(models())[2]
    for s in map(int,sys.argv[2:]):
        for m in sys.argv[1].split(','):
            if m.endswith('-lag'):
                trial(net,s,m[:-4],'lag')
                continue
            f=trial(net,s,m,'A')
            if m in ('manual','fixed'):
                for a in 'BC':trial(net,s,m,a,f)
            del f
