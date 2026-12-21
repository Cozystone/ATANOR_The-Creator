"""Diagnostic replay only. No temporary probe or order label leaves this file."""
from rung24_match import *
from rung23_diag import feat,fit,predict
def make(law):
    x,k,h,t,drain=torch.load(cache/f'rung24_{law}.pt',map_location='cpu',weights_only=True)
    net,g=parent('home12')
    basis=Slots(net,1,g).slow.basis.cpu()
    keys=[k,(h@basis.T).tanh()]
    rates=[]
    for key in keys:
        key=F.normalize(key)
        same=(t[:,None,1]==t[None,:,1])&(t[:,None,0]>=t[None,:,0]+2)&(key@key.T>.98)
        prev=(same*torch.arange(1,len(t)+1)).amax(1)-1
        v=prev>=0
        rates.append([int(v.sum()),int(((t[:,3].sign()==t[prev,3].sign())&v).sum())])
    pairs=[]
    for i in range(512):
        ids=torch.where(t[:,1]==i)[0]
        if not len(ids):continue
        j=ids[0]
        other=ids[t[ids,2]!=t[j,2]]
        if not len(other) and law!='time':continue
        pairs.append([int(j),int(other[0]) if len(other) else int(j)])
    p=torch.tensor(pairs)
    a=x[p[:,0]].clone();b=x[p[:,1]].clone()
    if law=='order':
        a2=a.clone();a2[:,482:491]=b[:,482:491];b=a2
    if law=='time':b=a.clone()
    if law=='place':
        for z in (a,b):
            pic=z[:,:480].view(-1,3,160)
            pic.copy_(pic.mean(1,keepdim=True).expand_as(pic).clone())
    if law!='order':b[:,482:491]=a[:,482:491]
    b[:,480:482]=a[:,480:482];b[:,491:]=a[:,491:]
    for z in (a,b):
        z[:,480]=0;z[:,481]=.45
    return torch.stack([a,b],1).to(M.DEV),drain,rates
@torch.no_grad()
def replay(x,drain,law,hidden,block):
    net,g=parent('home12');n=len(x)
    parts=[]
    for flip in (0,1):
        c=Slots(net,n,g);c.block=bool(block)
        def step(z):
            a=c.act(z)
            if hidden:c.q=c.slow.key(c.h)
            return a
        t=law=='time'
        for beat in range(36 if t else 34):
            cue=(beat%12==0 if t else beat%17==0)
            j=beat//(12 if t else 17)
            z=x[:,j%2].clone()
            if not cue:
                z[:,:480]=0;z[:,480]=c.r;z[:,482:491]=c.last
            a=step(z)
            delta=0.
            if cue:
                a.fill_(4)
                delta=([W.GAIN,0.,-W.HARM][(j-flip)%3] if t else W.GAIN if j==flip else -W.HARM)
            r=W.O.whole((z[:,481]+delta-drain).clamp(0,1))-W.O.whole(z[:,481])
            c.observe(a,torch.ones_like(a,dtype=torch.bool),r)
        old=c.h
        for j in range(1 if t else 2):
            c.h=old
            z=x[:,j];a=step(z)
            ha=torch.cat([c.h[:,None].expand(-1,9,-1),c.eye.expand(n,-1,-1)],2)
            near=net.fore(ha,z[:,None].expand(-1,9,-1))[:,:,480]
            b=(net.far[0].bias+c.h@net.far[0].weight[:,:128].T)[:,:,None]+c.p
            parts.append((c.q,c.S,near,b,torch.full_like(a,int(j==flip)),a))
    return [torch.stack(z,1) for z in zip(*parts)]
def measure(law,hidden,block,x,drain):
    net,_=parent('home12')
    w=net.far[2].weight.detach()[:,:,None]
    n=len(x);m=n//2
    q,s,nr,z,y,a=replay(x,drain,law,hidden,block)
    train=[t[:m].flatten(0,1) for t in (q,s,nr,z,y)]
    test=[t[m:].flatten(0,1) for t in (q,s,nr,z,y,a)]
    k,v,p,b,u=train
    qt,st,nt,zt,yt,at=test
    linear=predict(feat(qt,st),fit(feat(k,v),u))>0
    vals=[(at==4)==yt.bool(),linear==yt.bool()]
    for seed in (241,242):
        torch.manual_seed(seed)
        r=Read().to(M.DEV);opt=torch.optim.Adam(r.parameters(),lr=.003)
        for _ in range(1500):
            i=torch.randint(len(k),(256,),device=M.DEV)
            logits=score(p[i],b[i]+r(k[i],v[i]),w)
            gap=logits[:,4]-torch.cat([logits[:,:4],logits[:,5:]],1).amax(1)
            loss=F.softplus(-10*(2*u[i]-1)*gap).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():vals.append((score(nt,zt+r(qt,st),w).argmax(1)==4)==yt.bool())
    # Fixed final-decision swap, same pre-decision state. Not a selection test.
    with torch.no_grad():
        for mode in ('old','A','B'):
            for seed in (6,7):
                r=reader(seed,mode,net)
                for other in (False,True):
                    d=r(qt,st.roll(y.shape[1],0) if other else st)
                    vals.append((score(nt,zt+d,w).argmax(1)==4)==yt.bool())
    return torch.stack(vals,1).reshape(n-m,-1,len(vals)).cpu().numpy()
if __name__=='__main__':
    torch.set_num_threads(4)
    for law in sys.argv[1:]:
        x,d,rates=make(law)
        print(law,len(x),rates,flush=True)
        for h in (0,1):
            for block in (0,1):
                z=measure(law,h,block,x,d)
                print(h,block,z.mean((0,1))[:4],flush=True)
                np.savez_compressed(dst/f'rung24_probe_{law}{h}{block}.npz',rows=z,rates=rates)
