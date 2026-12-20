from omit_diag import *
class Doubt:
    """Native far input synapses. The statistics only govern plasticity."""
    def __init__(s,m,n,mode,rate):
        s.m=m;s.mode=mode;s.rate=rate
        s.W=m.far[0].weight[:,128:].detach()
        s.p=s.W.repeat(n,1,1)
        s.trace=s.p*0
        s.local=s.p*0
        s.expect=torch.zeros(n,device=M.DEV)
        s.age=s.expect.clone()
        s.i=torch.arange(n,device=M.DEV)
    def predict(s,h):
        m=s.m.far
        u=((m[0].bias+h@m[0].weight[:,:128].T)[:,:,None]+s.p).tanh()
        s.j=(1-u.square())*m[2].weight[:,:,None]
        return (u*m[2].weight[:,:,None]).sum(1)+m[2].bias
    def learn(s,a,r,x,al):
        chosen=torch.eye(9,device=x.device)[a]
        e=s.j*chosen[:,None]
        s.trace.lerp_(e,.12)
        s.local.lerp_(e,.012)
        s.age=torch.where(r>0,s.age*0,s.age+1)
        deficit=(1-x[:,481]).square()
        missed=(s.expect-r.clamp_min(0)).clamp_min(0)
        s.expect.lerp_(r.clamp_min(0),.035)
        need=deficit*(1-torch.exp(-s.age/32))
        if 'learned' in s.mode:need=missed.clamp_max(.1)*10*deficit
        if 'flat' in s.mode:need=deficit
        if 'flip' in s.mode:need=-need
        direction=s.trace if 'total' in s.mode else s.trace-s.local
        if 'loop' in s.mode:
            if not hasattr(s,'freq'):s.freq=torch.zeros_like(chosen)
            s.freq.lerp_(chosen,.06)
            direction=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)*s.freq[:,None].pow(4)
            need=1-torch.exp(-s.age/48)
            if 'flat' in s.mode:need=torch.ones_like(need)
            if 'control' in s.mode:direction=direction.roll(1,2)
        s.p.lerp_(s.W-s.rate*need[:,None,None]*direction,.15)
@torch.no_grad()
def test(net,seed,mode,rate,n=512):
    w=World(n,seed);g=Learner(n,'learned')
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);log=[]
    pl=Doubt(net,n,mode,rate)
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        j=torch.cat([h[:,None].expand(-1,9,-1),eye.expand(n,-1,-1)],2)
        z=net.pre(j)[:,:,480]+pl.predict(h)
        a=g.score(x,z).argmax(1)
        al=w.alive.clone();store=w.store.clone()
        last=eye[a]*al[:,None]
        r=10*w.step(a)[0]
        pl.learn(a,r,x,al)
        log.append(torch.stack([al,a,store,r,w.meals,w.harms],1))
    w.pool.shutdown()
    y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    print(seed,mode,rate,y.sum(0),flush=True)
    np.savez_compressed(dst/f'omit_{seed}_{mode}_{rate}.npz',y=y,log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for arg in sys.argv[2:]:
        m,r=arg.split(':');test(net,int(sys.argv[1]),m,float(r))
