"""Read-only diagnosis. Preserve object identity despite relocation, censor at next switch."""
from flow36 import *
def model(t):
    net,_,_,code=begin()
    if t!='home':
        sub={'0':'far35','X':'cross37'}.get(t[0],'flow36')
        d=torch.load(cache/sub/f'{t}.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(d['model'])
    return Agent(net.eval(),N,code)

@torch.no_grad()
def contacts(t):
    w=Rooms(N,32923000)
    c=ref(w,t) if t in ('learn','oracle') else model(t)
    rows=[]
    try:
        for j in range(192):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone()
            _,db,dp=w._rays(w.pos,w.yaw[:,None])
            dist,idx=db[:,:,0].min(1)
            can=(j>=w.dark)&al&(dist<=W.REACH)&(dist<dp[:,0])
            dr,k,dead=w.step(a);c.observe(a,al,dr)
            assert torch.equal(can&(a==4),k>=0)
            rows.append(torch.stack([k,dr>0,dead,al,torch.where(can,idx,-1)],1))
    finally:w.pool.shutdown()
    raw=torch.stack(rows,1).cpu().numpy()
    out=[]
    for i,x in enumerate(raw):
        a=x[w.cut[i]:min(w.cut[i]+96,w.cuts[i,1])]
        h=np.flatnonzero(a[:,0]>=0)
        ok=a[h[:3],1]
        f=int(len(h)>0 and not ok[0])
        p=h[0] if f else 0
        q=h[1] if f and len(h)>1 else len(a)
        nxt=f and q<len(a)
        out.append([w.law[i],int(w.two[i]),len(h)>0,len(h)>0 and ok[0],f,f and ok.any(),nxt,nxt and a[q,0]!=a[p,0],nxt and a[q,0]==a[p,0],f and not nxt and a[p:,2].any(),q-p if nxt else -1,f and ((a[p+1:q+1,4]>=0)&(a[p+1:q+1,4]!=a[p,0])).any(),len(a)-1-p if f else -1,nxt and a[q,1],a[0,3]])
    z=np.array(out,dtype=int)
    file={'X':'cross37_eval','F':'flow36_eval'}.get(t[0],'pair34_probe')
    old=np.load(dst/f'{file}{t}.npz')['own']
    assert np.array_equal(z[:,[3,5]],old[:,:2])
    np.save(dst/f'cross37_hit{t}.npy',z)
    print(t,z.sum(0),flush=True)

@torch.no_grad()
def age(t):
    c=model(t);w=W.World(N,34101000)
    f=c.net.far;rows=[]
    try:
        for j in range(1344):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            unit=((f[0].bias+c.h@f[0].weight[:,:128].T)[:,:,None]+c.p).tanh()
            far=(unit*f[2].weight[:,:,None]).sum(1)+f[2].bias
            al=w.alive.clone();pos=w.pos
            dr,k,dead=w.step(a);c.observe(a,al,dr)
            rows.append(torch.stack([al,far.gather(1,a[:,None])[:,0],10*dr,(w.pos-pos).norm(dim=1),far.mean(1),far.square().mean(1),a==1],1))
            if j==1151:assert np.array_equal(w.alive.cpu().numpy(),np.load(dst/f'flow36_long{t}.npz')['alive'][:,-1])
    finally:w.pool.shutdown()
    v=torch.stack(rows).cpu().numpy()
    y=np.zeros_like(v[:,:,0])
    for j in reversed(range(len(y)-1)):y[j]=R.FADE*v[j+1,:,0]*(v[j+1,:,2]+y[j+1])
    # Fixed 192-beat future including death. Also full observed tail through 1152.
    fixed=y[:1152]-R.FADE**192*y[192:]
    short=y[:1152]-R.FADE**np.arange(1151,-1,-1)[:,None]*y[1151]
    b,p,r,dist,mu,sq,walk=v[:1152].transpose(2,0,1)
    out=np.stack([b,p,p*p,fixed,(p-fixed)**2,abs(p-fixed),dist,mu,sq,walk,(p-short)**2],2)*b[:,:,None]
    np.save(dst/f'cross37_age{t}.npy',out.reshape(3,384,N,-1).sum(1))
    print(t,'age',flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:
        (age if t.startswith('a') else contacts)(t.removeprefix('a'))
