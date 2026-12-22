"""Four inherited scalar changes. World identifiers and touch labels never enter Revision."""
from rev41_ref import *
from joint4_data import anchor,desc
from rear2 import Core
import json
class Revision(Real):
    def __init__(s,net,n,genes,param):
        super().__init__(net,n,genes,'on')
        s.param=torch.as_tensor(param,dtype=torch.float32,device=M.DEV).reshape(-1,4).repeat_interleave(n//len(param),0)
        s.strength=torch.ones_like(s.val)
    def act(s,x):
        s.token,s.valid=anchor(x)
        gains=s.strength*torch.exp(s.param[:,2:])
        dw=sum(s.genes.write(desc(x,key),s.val[:,j],s.age[:,j])*gains[:,j,None,None] for j,key in enumerate(s.keys.unbind(1)))
        s.p=s.genes.origin+dw+s.trace
        a=Core.act(s,x)
        s.expected=s.net.fore(torch.cat([s.h,s.eye[a]],1),x)[:,480]
        return a
    def observe(s,a,al,change):
        same=(s.keys*s.token[:,None]).sum(2)>.996
        old=s.val
        super().observe(a,al,change)
        event=s.r.abs()>.15
        opposite=(old*s.r[:,None]<0)&event[:,None]
        missing=(~event)*s.expected.relu().tanh()
        dx=s.param[:,0,None]*opposite+s.param[:,1,None]*missing[:,None]*(old>0)
        written=(s.age==0)
        s.strength=torch.where(written,1.,(s.strength*torch.exp(dx*same*(al&s.valid)[:,None])).clamp(max=3.))
def copies(n,seed,m):
    w=room(n*m,seed,'color')
    for x in [w.role,w.val,w.food,w.col,w.q,w.boxn]:
        for j in range(1,m):x[n*j:n*(j+1)]=x[:n]
    for i in range(n,n*m):
        w.streams[i]=np.random.default_rng([seed,100,i%n])
        w.d[i].qpos[:]=w.q[i];w.d[i].mocap_pos[:]=w.d[i%n].mocap_pos
        W.mujoco.mj_forward(w.m,w.d[i])
    w._sync()
    return w
@torch.no_grad()
def trial(agent,seed,P,n=64,verify=False):
    m=len(P);w=copies(n,seed,m)
    c=Revision(agent.net,n*m,agent.genes,P)
    if verify:base=Real(agent.net,n*m,agent.genes,'on')
    integral=0
    try:
        for t in range(384):
            if t in (96,192,288):
                # Same role shifts per sibling, with one quarter of worlds stable.
                rng=np.random.default_rng(seed+t)
                d=rng.integers(1,3,n);d[:n//4]=0
                w.role=(w.role+torch.as_tensor(np.tile(d,m),device=M.DEV)[:,None])%3
                w.val=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)[w.role];w.food=w.role.argmin(1).cpu().numpy()
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone()
            if verify:
                assert torch.equal(base.act(x),a)
                assert torch.equal(a.view(m,n),a[:n].expand(m,n))
            dr,_,_=w.step(a)
            c.observe(a,al,dr)
            if verify:
                base.observe(a,al,dr)
                for k in ['h','val','keys','age','p','trace']:assert torch.equal(getattr(base,k),getattr(c,k))
            integral=integral+W.O.whole(w.store)
        v=integral.view(m,n).cpu().numpy()/384
        if verify:assert np.all(v==v[0])
        return v
    finally:w.pool.shutdown()
def run(i,verify=False):
    a=model('X'+str(i));p=np.zeros(4)
    if verify:
        trial(a,41590000+i,np.zeros((2,4)),32,True)
        print('identical',i,flush=True);return
    hist=[]
    for j in range(8):
        P=np.tile(p,(5,1));k=j%4
        P[:,k]+=np.array([0,-1,1,-2,2])*([1.,1.,.25,.25][k])/(1+j//4)
        v=trial(a,41600000+100*i+j,P)
        win=v.mean(1).argmax()
        p=P[win]
        hist.append(dict(step=j,candidates=P.tolist(),fitness=v.mean(1).tolist(),p=p.tolist()))
        print(i,j,p,v.mean(1),flush=True)
    (dst/f'rev41_train{i}.json').write_text(json.dumps(hist,indent=2))
if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i[-1]),i.startswith('v'))
