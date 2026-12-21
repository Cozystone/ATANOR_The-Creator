"""Variable physical rooms. Reference agents are evaluation only."""
from rung30_fit import *
import runpy
class Rooms(W.World):
    def __init__(s,n,seed):
        super().__init__(n,seed)
        rng=np.random.default_rng(seed+1033)
        s.two=rng.random(n)<.5
        for i in np.where(s.two)[0]:
            s.boxn[i,2]=-100
            s.d[i].mocap_pos[2,:2]=-100
            W.mujoco.mj_forward(s.m,s.d[i])
        s._sync()
        s.law=rng.integers(0,3,n)
        s.count=rng.integers(1,4,n)
        s.cuts=np.stack([rng.integers(x,x+32,n) for x in (64,160,256)],1)
        s.cuts[np.arange(3)>=s.count[:,None]]=999
        s.cut=s.cuts[:,0]
        s.phase=rng.integers(0,36,n)
        s.side=rng.choice([-1,1],n)
        r=s.role.cpu().numpy()
        r[s.two]=np.where(r[s.two].argsort(1).argsort(1)[:,:1]<r[s.two,1:2],[0,2,1],[2,0,1])
        s.maps=[r.copy()]
        for j in range(3):
            r=(r+rng.integers(1,3,(n,1)))%3
            r[s.two]=s.maps[-1][s.two][:,[1,0,2]]
            s.maps.append(r.copy())
        s.maps=np.stack(s.maps)
        s.effects=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)
        s.refresh()
    def refresh(s):
        j=(s.cuts<=s.t).sum(1)
        r=s.maps[j,np.arange(s.n)].copy()
        p=s.law==1
        u=s.boxn[:,:,0]*(s.side*(-1)**j)[:,None]
        u[s.two,2]=np.inf
        rank=u.argsort(1).argsort(1)
        rank[s.two]=np.array([0,2,1])[rank[s.two]]
        r[p]=rank[p]
        t=s.law==2
        r[t]=(((s.phase[t]+s.t)//12+j[t])%3)[:,None]
        s.role=torch.as_tensor(r,device=M.DEV)
        s.val=s.effects[s.role]
        s.food=r.argmin(1)
    def step(s,a):
        out=super().step(a)
        s.refresh()
        return out

def ref(w,mode):
    Ref=runpy.run_path(str(root/'E21-ceil21_lib.py'))['Ref']
    class Control(Ref):
        def target(s,pos,box):
            if mode=='learn':
                s.belief[w.two,2]=1
                return super().target(pos,box)
            a=super().target(pos,box)
            m=w.law==2
            a[m]=np.linalg.norm(box[m]-pos[m,None],axis=2).argmin(1)
            return a
        def act(s,x):
            a=super().act(x)
            if mode=='oracle':a[(a==4)&~(w.role==0).any(1)]=0
            return a
    return Control(w,'color',mode)

@torch.no_grad()
def measure(tag,seed,n,model=None):
    w=Rooms(n,seed)
    if model is not None:c=model
    elif tag=='home':c=Real(parent('home12')[0],n,parent('home12')[1],'on')
    else:c=ref(w,tag)
    history=[]
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone();dr,k,_=w.step(a)
            history.append(torch.stack([al,dr>0,k>=0],1))
            c.observe(a,al,dr)
    finally:w.pool.shutdown()
    h=torch.stack(history,1).cpu().numpy()
    a=h[np.arange(n)[:,None],w.cut[:,None]+np.arange(96)]
    mask=w.cut[:,None]+np.arange(96)<w.cuts[:,1,None]
    first=np.where(a[:,:,1]&mask,np.arange(96),96).min(1)
    return np.column_stack([w.law,w.two,w.count,w.alive.cpu().numpy(),h[np.arange(n),w.cut,0],first,(a[:,:,1]&mask&(a[:,:,2].cumsum(1)<=3)).any(1),w.meals.cpu().numpy()])
if __name__=='__main__':
    tag=sys.argv[1]
    data=np.concatenate([measure(tag,32000000+j,384) for j in range(3)])
    np.savez_compressed(dst/f'world32_{tag}.npz',rows=data)
    for x in [data]+[data[data[:,0]==i] for i in range(3)]:
        print(tag,len(x),x[:,3].mean(),(x[:,5]<96).mean(),x[:,6].mean(),flush=True)
