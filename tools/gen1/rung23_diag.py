from rung23 import *
from key22_eval import Erase
from key22_units import *
def port(net):
    p=Slow(net).to(M.DEV)
    p.load_state_dict(torch.load(dst/'key22_zero.pt',map_location=M.DEV,weights_only=True))
    return p
def feat(q,s):
    return torch.cat([q,s.flatten(1),(q[:,:,None]*s.transpose(1,2).flatten(1)[:,None]).flatten(1)],1)
def fit(x,y):
    mu=x.mean(0);sd=x.std(0).clamp_min(.0001)
    u=(x-mu)/sd
    target=y.float()*2-1
    weight=torch.linalg.solve(u.T@u+len(x)*.02*torch.eye(u.size(1),device=u.device),u.T@(target-target.mean()))
    return (mu,sd,weight,target.mean())
def predict(x,model):
    mu,sd,b,c=model
    return (x-mu)/sd@b+c
class Probe(Real):
    def __init__(s,net,n,g,on):
        super().__init__(net,n,g,on)
        s.port=port(net)
        s.S=s.h.new_zeros(n,16,4)
        s.tick=0
    def act(s,x):
        a=super().act(x)
        s.q=s.port.key(s.h)
        return a
    def observe(s,a,al,dr):
        super().observe(a,al,dr)
        s.S=s.port.write(s.S,s.q,s.last,s.r)
        s.tick+=1
@torch.no_grad()
def scene_log(cls,data,drain,law):
    logs=[]
    class Capture(cls):
        def act(s,x):
            a=super().act(x)
            if s.tick==34:logs.append((s.q,s.S,a))
            if known:
                touch,_=now(w)
                j=torch.where(touch&(a==4))[0];s.seen[j,k[j]]=True
            return a
    fn=inspect.getsource(key22b.test.__wrapped__).split('    for name in ')[0].replace('def test(', 'def runscene(')
    body=inspect.getsource(key22b.test.__wrapped__).split('        results=[]')[1].split('        scores.append')[0]
    env=dict(vars(key22b),Capture=Capture)
    exec(fn+"    for name in ['home']:\n        net,g=parent('home12')\n        def agent():return Capture(net,n,g,'on')\n        results=[]"+body,env)
    env['runscene'](data,drain,law)
    q,S,a=[torch.cat(z) for z in zip(*logs)]
    y=torch.tensor([1,0,0,1],device=a.device).repeat_interleave(len(data))
    return q,S,a,y
@torch.no_grad()
def bprobe():
    samples=[key22b.scenes(23005000+i) for i in range(16)]
    for law in ['color','mirror']:
        rows=[scene_log(Probe,*s,law) for s in samples]
        def design(rows):
            q,S,a,y=[torch.cat(u) for u in zip(*rows)]
            return [S.flatten(1),q,feat(q,S),torch.bmm(q[:,None],S).squeeze(1),feat(q,S.roll(1,0))],a,y
        x,_,y=design(rows[:8])
        u,a,v=design(rows[8:])
        ref=[predict(b,fit(m,y))>0 for m,b in zip(x[:4],u)]
        ref.append(predict(u[-1],fit(x[2],y))>0)
        z=torch.stack([v,a==4,*ref],1).cpu().numpy()
        print(law,len(v)//4,(z[:,1:]==z[:,:1]).mean(0),flush=True)
        np.savez_compressed(dst/f'rung23_diag_{law}.npz',rows=z)
def now(w):
    _,d,p=w._rays(w.pos,w.yaw[:,None])
    v,k=d[:,:,0].min(1)
    return ((v<=W.REACH)&(v<p[:,0])&w.alive),k
@torch.no_grad()
def touchfit():
    net,g=parent('home12')
    xs=[];ys=[]
    for j in range(5):
        n=512;w=room(n,23006000+j*10,'color');c=Probe(net,n,g,'on')
        last=torch.full_like(w.role,-1)
        try:
            for t in range(768):
                if t and not t%96:change(w,'color',23006100+j*10+t//96)
                x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
                a=c.act(x);al=w.alive.clone()
                dr,k,_=w.step(a)
                i=torch.where(al&(k>=0))[0]
                y=last[i,k[i]];ii=i[y>=0]
                xs.append(feat(c.q[ii],c.S[ii]));ys.append(y[y>=0])
                last[i,k[i]]=(dr[i]>0).long()
                c.observe(a,al,dr)
        finally:w.pool.shutdown()
        print(j,sum(map(len,ys)),flush=True)
        if j==3:
            model=fit(torch.cat(xs),torch.cat(ys))
            torch.save(model,cache/'rung23_ridge.pt')
            xs=[];ys=[]
    y=torch.cat(ys);pred=predict(torch.cat(xs),model)>0
    print(len(y),float(y.float().mean()),float((pred==y).float().mean()),[float((pred[y==k]==k).float().mean()) for k in [0,1]],flush=True)
    np.savez_compressed(dst/'rung23_diag_real.npz',rows=torch.stack([y,pred],1).cpu().numpy())
@torch.no_grad()
def direct(known=False):
    model=torch.load(cache/'rung23_ridge.pt',weights_only=True,map_location=M.DEV)
    class Direct(Probe):
        def act(s,x):
            a=super().act(x)
            ok,k=now(w)
            if known:
                if not hasattr(s,'seen'):s.seen=torch.zeros_like(w.role,dtype=torch.bool)
                ok=ok&s.seen.gather(1,k[:,None])[:,0]
            i=torch.where(ok)[0]
            if len(i):
                v=predict(feat(s.q[i],s.S[i]),model)
                a[i]=torch.where(v>0,4,torch.where(a[i]==4,0,a[i]))
            if known:
                touch,_=now(w)
                j=torch.where(touch&(a==4))[0];s.seen[j,k[j]]=True
            return a
    # Access exact reach only for this offline measurement, never for training.
    rows=[]
    for j in range(4):
        w,base,seed=harness(0,'home',j)
        c=Direct(base.net,512,base.genes,'on')
        try:
            play(w,c,96);logs=[]
            for k in range(7):
                change(w,'color',seed+100+k)
                y,_=play(w,c,96)
                logs.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1).numpy())
            rows.append(np.stack(logs))
        finally:w.pool.shutdown()
    z=np.concatenate(rows,1)
    np.savez_compressed(dst/('rung23_0_known.npz' if known else 'rung23_0_direct.npz'),rows=z)
    print((z[:,:,1].sum(1)/z[:,:,0].sum(1)).mean(),z[-1,:,2].mean())
if __name__=='__main__':
    for t in sys.argv[1:]:globals()[t]()

