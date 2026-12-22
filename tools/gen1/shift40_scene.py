"""Evaluate only: same initial poses, either keep or swap food and harm at beat 96."""
from shift40 import *
from swap39 import layout
import pandas as pd
@torch.no_grad()
def scene40(i,flip,mirror):
    seed=40720111
    w=room(N,seed,'color')
    a=model('X'+str(i))
    c=Real(a.net,N,a.genes,'on')
    past=np.zeros((N,3),int)
    when=np.full(N,-1);pick=when.copy();answer=when.copy()
    rows={}
    try:
        for t in range(288):
            if t==96 and flip:
                w.role=2-w.role
                w.val=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)[w.role]
                w.food=w.role.argmin(1).cpu().numpy()
            act=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone()
            dr,k,_=w.step(act);c.observe(act,al,dr)
            ix=k.cpu().numpy();hit=np.flatnonzero(ix>=0)
            if t<96:
                past[hit,ix[hit]]=1+w.role[hit,ix[hit]].cpu().numpy()
                continue
            new=False
            for j in hit:
                if when[j]>=0:
                    if t-when[j]<=96 and answer[j]<0:answer[j]=ix[j]
                    continue
                if t>=192:continue
                u=ix[j];when[j]=t;pick[j]=u
                r=int(w.role[j,u])
                if r==1:continue
                b=int((w.role[j]==1).long().argmax())
                xy,deg,d=layout(w,j,u,b)
                if xy is None:continue
                if mirror:xy=xy[::-1]
                w.boxn[j,[u,b]]=xy;w.d[j].mocap_pos[[u,b],:2]=xy
                new=True
                rows[j]=[i,flip,mirror,j,t,past[j,u],r,u,b,deg,float(dr[j])]
            if new:w._sync()
    finally:w.pool.shutdown()
    return [row+[answer[j]] for j,row in rows.items()]
if __name__=='__main__':
    for i in range(5):
        rows=[]
        for f in range(2):
            for m in range(2):rows.extend(scene40(i,f,m))
        data=pd.DataFrame(rows,columns='line flip mirror world t prior role obj alt deg outcome answer'.split())
        assert data.groupby(['flip','world']).size().eq(2).all()
        assert data.groupby('world')['obj'].nunique().max()==1
        data.to_csv(dst/f'shift40_scene{i}.csv',index=False)
        print(i,len(data),flush=True)

