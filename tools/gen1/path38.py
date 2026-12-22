"""Read-only replay. Roles and geometry are recorded before respawn. Never used by the policy."""
from cross37_diag import *
import pandas as pd

@torch.no_grad()
def run(tag):
    long=tag.startswith('L'); t=tag.lstrip('L')
    w=W.World(N,34101000) if long else Rooms(N,32923000)
    c=ref(w,t) if t=='learn' else model(t)
    rows=[];pieces=[]
    walls={w.m.geom(i).id for i in ('ws','wn','ww','we')}
    boxes={i for i in range(w.m.ngeom) if w.m.body(w.m.geom_bodyid[i]).name.startswith('box')}
    assert len(boxes)==3
    try:
        for j in range(1152 if long else 384):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();pos=w.pos;yaw=w.yaw;role=w.role;box=w.box
            if t!='learn' and not long:
                f=c.net.far
                unit=((f[0].bias+c.h@f[0].weight[:,:128].T)[:,:,None]+c.p).tanh()
                far=(unit*f[2].weight[:,:,None]).sum(1)+f[2].bias
                hand=far[:,4];margin=hand-torch.cat((far[:,:4],far[:,5:]),1).amax(1)
            else:hand=margin=yaw*0
            dr,k,dead=w.step(a);c.observe(a,al,dr)
            wall=np.zeros(N);obj=wall.copy()
            for i,d in enumerate(w.d):
                if d.ncon:
                    ids=set(d.contact.geom[:d.ncon].flatten())
                    wall[i]=bool(ids & walls);obj[i]=bool(ids & boxes)
            touch=torch.tensor(np.stack([wall,obj,w.touch.max(1)>0]),device=M.DEV).float()
            r=torch.stack([al,a,k,dead,dr,hand,margin,(w.pos-pos).norm(dim=1),(w.yaw-yaw).abs(),*touch],1)
            if not long:r=torch.cat([r,pos,yaw[:,None],role,box.flatten(1),w.pos],1)
            rows.append(r)
            if long and (j+1)%384==0:
                x=torch.stack(rows,1).cpu().numpy()
                parts=[]
                for i in range(N):
                    b=x[i,x[i,:,0]>0]
                    fw=b[:,1]==1;coll=b[:,9:11].any(1)
                    parts.append([len(b),fw.sum(),b[:,7].sum(),b[fw,7].sum(),(fw&coll).sum(),b[fw&coll,7].sum(),(fw&(b[:,9]>0)).sum(),(fw&(b[:,10]>0)).sum(),(fw&(b[:,11]>0)).sum(),(fw[1:]&fw[:-1]).sum(),b[:,8].sum(),(b[:,2]>=0).sum()])
                pieces.append(parts);rows=[]
    finally:w.pool.shutdown()
    if long:
        src=dst/(f'cross37_eval{t}.npz' if t.startswith('X') else f'flow36_long{t}.npz')
        assert np.array_equal(w.alive.cpu().numpy(),np.load(src)['alive'][:,-1])
        np.save(dst/f'path38_{tag}.npy',pieces);return
    raw=torch.stack(rows,1).cpu().numpy()
    refhit=np.load(dst/f'cross37_hit{t}.npy')
    out=[]
    for i,x in enumerate(raw):
        y=x[w.cut[i]:min(w.cut[i]+96,w.cuts[i,1])]
        h=np.flatnonzero(y[:,2]>=0)
        failure=len(h)>0 and y[h[0],4]<=0
        assert bool(refhit[i,4])==failure
        if not failure:continue
        p=h[0];q=h[1] if len(h)>1 else len(y)
        b=y[p];idx=int(b[2]);end=q<len(y)
        cat=('repeat' if y[q,2]==idx else 'switch') if end else ('death' if y[p:,3].any() else 'timeout')
        assert [cat=='switch',cat=='repeat',cat=='death']==list(refhit[i,7:10])
        steps=y[p+1:q];steps=steps[steps[:,0]>0]
        path=np.vstack([b[12:14],y[p:p+len(steps)+1,24:26]])
        excursion=np.linalg.norm(path-path[0],axis=1)
        prev=b[18:24].reshape(3,2);boxes=x[w.cut[i]+p+1,18:24].reshape(3,2)
        dist=np.linalg.norm(path[:,None]-boxes,axis=2)
        alt=np.delete(dist,idx,axis=1).min(1)
        fw=steps[:,1]==1;coll=steps[:,9:11].any(1)
        start=y[p+1,14] if p+1<len(y) else b[14]
        def angle(j):
            dx,dy=boxes[j]-path[1]
            return abs(np.angle(np.exp(1j*(np.arctan2(dy,dx)-start))))
        series=[]
        for j in h:
            if y[j,2]!=idx:break
            series.append(y[j,5])
        out.append(dict(tag=t,world=i,law=w.law[i],two=int(w.two[i]),role=int(b[15+idx]),cat=cat,delta=b[4],shift=np.linalg.norm(prev[idx]-boxes[idx]),gap=q-p if end else np.nan,
          maxaway=max(excursion),final=excursion[-1],travel=np.linalg.norm(np.diff(path,axis=0),axis=1).sum(),same0=dist[1,idx],other0=alt[1],sameEnd=dist[-1,idx],otherEnd=alt[-1],otherMin=min(alt[1:]),sameAngle=angle(idx),otherAngle=min(angle(j) for j in range(2 if w.two[i] else 3) if j!=idx),
          n=len(steps),fw=fw.sum(),turn=steps[:,8].sum(),left=(steps[:,1]==2).sum(),right=(steps[:,1]==3).sum(),wall=(fw&(steps[:,9]>0)).sum(),box=(fw&(steps[:,10]>0)).sum(),blocked=(fw&coll).sum(),touch=(fw&(steps[:,11]>0)).sum(),fd=steps[fw,7].sum(),
          first=b[5],second=y[q,5] if end else np.nan,margin=b[6],margin2=y[q,6] if end else np.nan,role2=int(y[q,15+idx]) if end else -1,correct2=int(end and y[q,4]>0),chain=len(series),third=series[2] if len(series)>2 else np.nan,contacts=(x[:,2]>=0).sum()))
    pd.DataFrame(out).to_csv(dst/f'path38_{t}.csv',index=False)
    np.save(dst/f'path38_count{t}.npy',(raw[:,:,2]>=0).sum(1))
    print(t,W.REACH,len(out),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:run(t)
