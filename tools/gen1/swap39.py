"""Counterfactual first miss. Reproduce each prefix including shared batch RNG respawns."""
from cross37_diag import *
import pandas as pd

def layout(w,i,k,b):
    # Mirror around trunk heading. Keep any third box fixed. No forced moves of the body.
    x,y,yaw=w.q[i,:3]
    for deg in (30,35,40,50,60,75,90,110,130,145):
        u=yaw+np.deg2rad([-deg,deg])
        for d in (2.,1.75,2.25,1.5,2.5,1.25):
            xy=np.array([x,y])+d*np.stack([np.cos(u),np.sin(u)],1)
            if xy.min()<.5 or xy.max()>6.5:continue
            if np.max(abs(xy[0]-xy[1]))<.95:continue
            if np.min(np.max(abs(xy-w.boxn[i,3-k-b]),axis=1))<.95:continue
            return xy,deg,d
    return None,0,0

def arm(tag,mode,cache39,mute=None):
    w=Rooms(N,32923000)
    learn=tag=='learn'
    c=ref(w,'learn') if learn else model(tag.split('_')[0])
    if tag.endswith('_bare'):c.on='trace' # only color lookup off; retain the inherited repetition trace
    changes=cache39.setdefault('moves',{})
    original=w._place_box
    if mode=='base':
        def place(i,j):
            original(i,j);changes[w.t,i,j]=w.boxn[i,j].copy()
    else:
        def place(i,j):
            p=changes.get((w.t,i,j))
            if p is None:original(i,j)
            else:
                w.boxn[i,j]=p;w.d[i].mocap_pos[j,:2]=p
    w._place_box=place
    first=np.full(N,-1);fail=np.full(N,-1);other=fail.copy();role=fail.copy()
    result=np.full(N,-1);death=np.zeros(N,int);deg=death.copy();radius=np.zeros(N)
    if mute:
        write=c.genes.write
        def gated(d,outcome,age):
            z=write(d,outcome,age)
            mask=torch.as_tensor(fail>=0,device=M.DEV)
            if mute=='positive':mask=mask&(outcome>0)
            if mute=='negative':mask=mask&(outcome<0)
            return z.masked_fill(mask[:,None,None],0)
        c.genes.write=gated
    limit=np.minimum(w.cut+96,w.cuts[:,1])
    tape=[];states=[];features=[]
    for j in range(192):
        ids=np.flatnonzero((first==j-1)&(fail>=0))
        if len(ids):
            for i in ids:
                k,b=fail[i],other[i]
                z=[w.d[i].qpos,w.d[i].qvel,w.boxn[i].ravel(),w.touch[i]]
                for a in (['belief','prev','since'] if learn else ['h','keys','val','trace','age','freq','last','r']):
                    v=getattr(c,a)[i]
                    z.append(np.atleast_1d(v.cpu().numpy() if torch.is_tensor(v) else v).ravel())
                z=np.concatenate(z+[np.array([w.store[i].item()])])
                if mode=='base' and not mute:cache39[i]=z
                else:assert np.array_equal(z,cache39[i]),(tag,i,j)
                if mode=='base':continue
                if mode=='swap':xy=w.boxn[i,[b,k]].copy()
                else:
                    xy,deg[i],radius[i]=layout(w,i,k,b)
                    if xy is None:continue
                    if mode=='right':xy=xy[::-1]
                w.boxn[i,[k,b]]=xy
                w.d[i].mocap_pos[[k,b],:2]=xy
            if mode!='base':w._sync();w.refresh()
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        a=c.act(x);al=w.alive.clone()
        active=(fail>=0)&(result<0)&(death==0)&(j<limit)&(first<j)
        take=np.flatnonzero(active)
        if not learn and mode=='base' and len(take):
            f=c.net.far
            unit=((f[0].bias+c.h@f[0].weight[:,:128].T)[:,:,None]+c.p).tanh()
            far=(unit*f[2].weight[:,:,None]).sum(1)+f[2].bias
            _,dist,_=w._rays(w.eye,w.gaze[:,None]-W.O.COLS.to(M.DEV)[None])
            near,key=dist.min(1);center=near[:,31:33].min(1).values
            idx=key.gather(1,(31+near[:,31:33].argmin(1))[:,None])[:,0]
            lab=torch.tensor(fail,device=M.DEV)
            seen=((key==lab[:,None])&near.isfinite()).any(1)
            q=torch.stack([idx,center,seen,a,far[:,1],far[:,1]-far[:,[2,3]].amax(1),w.store,w.nyaw,w.pitch],1)
            features.append(q[take].cpu().numpy());states.append(c.h[take].cpu().numpy())
            tape.append(np.column_stack([take,j-first[take]]))
        roles=w.role
        dr,k,died=w.step(a);c.observe(a,al,dr)
        k=k.cpu().numpy();death[active&died.cpu().numpy()&(k<0)]=1
        m=active&(k>=0);result[m]=k[m]
        fresh=(j>=w.cut)&(j<limit)&(first<0)&(k>=0)
        first[fresh]=j
        bad=fresh&(dr.cpu().numpy()<=0)
        role[bad]=roles.cpu().numpy()[bad,k[bad]];fail[bad]=k[bad]
        death[bad&died.cpu().numpy()]=1
        for i in np.flatnonzero(bad):
            other[i]=(k[i]+1+(i%2 if not w.two[i] else 0))%(3-int(w.two[i]))
    w.pool.shutdown()
    del w._place_box
    if mute:del c.genes.write
    if mode=='base' and not mute:
        if not tag.endswith('_bare'):
            p=np.load(dst/f'cross37_hit{tag}.npy')
            assert np.array_equal(p[:,4],fail>=0)
            assert np.array_equal(p[:,8],(fail>=0)&(result==fail))
        if not learn:
            np.savez_compressed(dst/f'swap39_{tag}.npz',rows=np.concatenate(tape),h=np.concatenate(states),q=np.concatenate(features),colors=w.col.cpu().numpy())
    return pd.DataFrame(dict(tag=tag,world=np.arange(N),law=w.law,n=3-w.two.astype(int),first=first,fail=fail,alt=other,role=role,deg=deg,radius=radius,chosen=result,death=death))

@torch.no_grad()
def run(tag):
    book={}
    for m in ('base','swap','left','right'):
        z=arm(tag,m,book)
        if m=='base':out=z
        else:
            for k in ['first','fail','alt','role']:assert np.array_equal(out[k],z[k])
            out[m]=z.chosen;out['dead_'+m]=z.death
            if m=='left':out['deg']=z.deg;out['radius']=z.radius
        print(tag,m,sum(z.fail>=0),flush=True)
    out[out.fail>=0].to_csv(dst/f'swap39_{tag}.csv',index=False)
@torch.no_grad()
def paired(tag):
    book={}
    arm(tag,'base',book)
    old=pd.read_csv(dst/f'swap39_{tag}.csv').set_index('world')
    for mute in ('all','positive','negative'):
        for m in ('left','right'):
            z=arm(tag,m,book,mute).loc[old.index]
            assert np.array_equal(z.fail,old.fail) and np.array_equal(z.deg,old.deg)
            old[m+mute]=z.chosen
        print(tag,mute,flush=True)
    old.to_csv(dst/f'swap39_mute{tag}.csv')
if __name__=='__main__':
    for tag in sys.argv[1:]:
        import gc
        if tag.startswith('mute'):paired(tag[4:])
        else:run(tag)
        gc.collect()

