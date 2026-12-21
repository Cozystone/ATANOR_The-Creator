from rung23_eval import *
from rung23_diag import now
from assay import TestRoom
@torch.no_grad()
def record(seed,block,law='color',n=512):
    net,g=parent('home12');c=Slots(net,n,g,'off');c.block=block
    w=room(n,seed,law)
    rows=[];seen=torch.zeros_like(w.role,dtype=torch.bool)
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);ok,obj=now(w);al=w.alive.clone()
            m=ok&seen[c.i,obj]
            ha=torch.cat([c.h[:,None].expand(-1,9,-1),c.eye.expand(n,-1,-1)],2)
            near=net.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
            z=(net.far[0].bias+c.h@net.far[0].weight[:,:128].T)[:,:,None]+c.p
            prev=c.last.argmax(1)
            label={'color':obj,'place':w.box[:,:,0].argsort(1).argsort(1)[c.i,obj],'order':prev,'time':(t+torch.zeros_like(obj))%36}[law]
            dr,hit,_=w.step(a)
            event=(hit>=0)&al&(dr.abs()>.015)
            seen[c.i[event],hit[event]]=True
            rows.append(torch.cat([c.q,c.S.flatten(1),near,z.flatten(1),c.h,torch.stack([a,al,m,ok,event,label,dr],1)],1).cpu())
            c.observe(a,al,dr)
    finally:w.pool.shutdown()
    return torch.stack(rows)
def score(n,z,w):return n+(z.tanh()*w).sum(1)
@torch.no_grad()
def analyze(v,seed,mode):
    net,g=parent('home12');w=net.far[2].weight[:,:,None]
    r=reader(seed,mode,net)
    rows=[]
    for b in v.split(16):
        x=b.to(M.DEV).flatten(0,1)
        q=x[:,:16];s=x[:,16:80].view(-1,16,4);n=x[:,80:89];z=x[:,89:665].view(-1,64,9)
        t=s.view(len(b),-1,16,4).roll(1,1).flatten(0,1)
        d=r(q,s);e=r(q,t)
        off=score(n,z,w);on=score(n,z+d,w);swap=score(n,z+e,w)
        a=off.argmax(1);top=on.topk(2).values
        rows.append(torch.cat([x[:,-7:],(on-off).abs(),torch.stack([on.argmax(1)!=a,(s-t).abs().mean((1,2)),(d-e).abs().mean((1,2)),(on-swap).abs().amax(1),top[:,0]-top[:,1],on.argmax(1)!=swap.argmax(1),on.argmax(1),swap.argmax(1),s.abs().sum((1,2))>0],1)],1).cpu())
    z=torch.cat(rows).numpy()
    z=z[z[:,1]>0]
    out=[]
    for j in (0,1):
        u=z[z[:,2]==j]
        y=u[(u[:,3]>0)&(u[:,4]>0)]
        vals=[len(u),*u[:,7:16].mean(0,dtype=float),*u[:,16:].mean(0,dtype=float),len(y)]
        vals.extend([float(((y[:,i]==4)==(y[:,6]>0)).mean()) for i in (22,23)])
        vals.extend([[len(k),float(k[:,16].mean()) if len(k) else None] for k in [u[u[:,0]==a] for a in range(9)]])
        out.append(vals)
    print(seed,mode,[(k[0],k[10],k[17],k[19:22]) for k in out],flush=True)
    return out
def reader(seed,mode,net):
    return bind(seed,'on')(net,1,parent('home12')[1],'on').reader
if __name__=='__main__':
    for block in (0,1):
        v=record(24110000,bool(block))
        torch.save(v,cache/f'rung24base{block}.pt')
        out=[analyze(v,s,'old') for s in (6,7)]
        (dst/f'rung24_old{block}.json').write_text(json.dumps(out))
