"""Offline only. Replay audited training contacts, fork all nine first actions."""
from rung30_fit import *
import mujoco as mj
spec=mj.mjtState.mjSTATE_INTEGRATION
def capture(w,j):
    v=np.empty(mj.mj_stateSize(w.m,spec))
    mj.mj_getState(w.m,w.d[j],v,spec)
    return v
N=512
def room31(seed,b):
    return Triple(N,23100000+10000+seed*100+b)

def select(seed,b,u):
    path=dst/f"rung{28 if seed==2 else 23}_sign{seed}.npz"
    rows=np.load(path)['rows']
    rows=rows[(rows[:,0]//N==b)&(rows[:,2]>=0)&(rows[:,3]==0)]
    w=room31(seed,b)
    pose=[];boxes=[];hits=[];roles=[]
    try:
        for t in range(384):
            pose.append(w.q[:,:3].copy());boxes.append(w.boxn.copy())
            dr,k,_=w.step(u[:,t,0].long())
            assert torch.equal(dr*10,u[:,t,1])
            hits.append(k.cpu().numpy());roles.append(w.role.clone())
        pose.append(w.q[:,:3].copy())
    finally:w.pool.shutdown()
    pose=np.stack(pose);boxes=np.stack(boxes);hits=np.stack(hits)
    acts=u[:,:,0].cpu().numpy()
    out=[]
    for ix,t,prev,_,same,pos in rows.astype(int):
        i=ix%N;k=hits[t,i];assert k>=0 and acts[i,t]==4
        out.append([i,t,t,prev,pos,same,k])
        start=max(w.dark,prev+1,t-48)
        # No intervening contact. Identify the start of the final run of
        # trunk turns toward this very box, using its pre-contact position.
        last=np.flatnonzero(hits[start:t,i]>=0)
        if len(last):start+=last[-1]+1
        z=pose[start:t+1,i];v=boxes[t,i,k]-z[:,:2]
        angle=np.arctan2(v[:,1],v[:,0])
        err=np.abs(np.angle(np.exp(1j*(angle-z[:,2]))))
        a=acts[i,start:t]
        good=np.isin(a,[2,3])&(np.diff(err)<0)&(np.diff(z[:,2])*(5-2*a)>0)
        if good.any():
            j=np.flatnonzero(good)[-1]
            while j and good[j-1]:j-=1
            out.append([i,start+j,t,prev,pos,same,k])
    return np.array(sorted(out,key=lambda x:x[1])),torch.stack(roles)

def snapshot(seed,b,u,rows,net,g):
    w=room31(seed,b);c=Real(net,N,g,'on')
    states=[];phy=[];arrays=[]
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x)
            assert torch.equal(a,u[:,t,0].long()),t
            i=rows[rows[:,1]==t,0]
            if len(i):
                ha=torch.cat([c.h[i,None].expand(-1,9,-1),c.eye.expand(len(i),-1,-1)],2)
                n=net.fore(ha,x[i,None].expand(-1,9,-1))[:,:,480]
                z=(net.far[0].bias+c.h[i]@net.far[0].weight[:,:128].T)[:,:,None]+c.p[i]
                p=score(n,z,net.far[2].weight[:,:,None])
                states.append([p,w.col[i],w.store[i]]+[getattr(c,key)[i] for key in fields])
                phy.extend(capture(w,j) for j in i)
                arrays.append((w.q[i],w.boxn[i],w.touch[i]))
            alive=w.alive.clone();dr,_,_=w.step(a);c.observe(a,alive,dr)
    finally:w.pool.shutdown()
    return phy,[np.concatenate(x) for x in zip(*arrays)],[torch.cat(x) for x in zip(*states)]

fields='h freq trace keys val age j token valid'.split()
@torch.no_grad()
def run(seed,b):
    net,g=parent('home12')
    _,u=torch.load(directory(1,seed)/f'{b}.pt',map_location='cpu',weights_only=True)
    del _
    u=u.to(M.DEV)
    rows,roles=select(seed,b,u)
    phy,arrays,states=snapshot(seed,b,u,rows,net,g)
    results=[]
    for start in range(0,len(rows),384):
        sl=slice(start,start+384)
        results.append(branch(rows[sl],phy[sl],[x[sl] for x in arrays],[x[sl] for x in states],net,g,roles,u,seed,b,start))
    actual,runner,dr=map(np.concatenate,zip(*results))
    np.savez_compressed(dst/f'rung31_{seed}_{b}.npz',rows=rows,actual=actual,runner=runner,dr=dr)
    print(seed,b,'done',flush=True)

def branch(rows,phy,arrays,states,net,g,roles,u,seed,b,start):
    n=len(rows);i,t=rows[:,:2].T
    actual=u[i,t,0].long();p=states[0]
    runner=p.masked_fill(F.one_hot(actual,9).bool(),-torch.inf).argmax(1)
    # Fixed role timetable, identical per-event respawn stream across arms.
    w=W.World(n,31000000+seed*100+b)
    assert not W.SKIN and w.mode=='none'
    w.t=w.dark;w.col=states[1]
    print(seed,b,n,'fork',flush=True)
    def place(j,k):
        w.rng=streams[j]
        W.World._place_box(w,j,k)
    w._place_box=place
    results=[]
    try:
        for arm in range(9):
            streams=[np.random.default_rng([31001,seed,b,start+j]) for j in range(n)]
            for d,v in zip(w.d,phy):mj.mj_setState(w.m,d,v,spec)
            w.q,w.boxn,w.touch=[a.copy() for a in arrays];w._sync()
            w.store=states[2].clone();w.alive.fill_(True)
            w.meals.zero_();w.harms.zero_();w.t=w.dark
            c=Real(net,n,g,'on')
            for k,v in zip(fields,states[3:]):setattr(c,k,v.clone())
            total=[]
            for j in range(96):
                if j==0:a=torch.full_like(actual,arm)
                else:a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
                w.role=roles[np.minimum(t+j,383),i];w.val=w.store.new_tensor([W.GAIN,0.,-W.HARM])[w.role]
                alive=w.alive.clone();dr,_,_=w.step(a)
                if not j:
                    mask=actual==arm
                    assert torch.equal((10*dr)[mask],u[i,t,1][mask])
                c.observe(a,alive,dr);total.append(dr)
            results.append(torch.stack(total,1).cpu().numpy())
    finally:w.pool.shutdown()
    return actual.cpu().numpy(),runner.cpu().numpy(),np.stack(results,1)
if __name__=='__main__':
    for x in sys.argv[1:]:run(*map(int,x))

