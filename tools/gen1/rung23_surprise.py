from rung23 import *
@torch.no_grad()
def read(seed,on):
    net,g=parent('home12')
    w=room(512,seed,'color')
    c=Real(net,512,g,'on') if on else Bare(net,512,(None,'off'),'off')
    rows=[]
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone()
            dr,_,_=w.step(a);c.observe(a,al,dr)
            p=net.fore(torch.cat([c.h,c.last],1),x)
            if t>=2:
                m=((p0-x).square()/net.var()).mean(1)
                d=((x0-x).square()/net.var()).mean(1)
                rows.append(torch.stack([m,d,a!=a0,al&w.alive],1).cpu())
            p0,x0,a0=p,x,a
    finally:w.pool.shutdown()
    z=torch.stack(rows[:-1])
    m,d,s=z[z[:,:,3]>0][:,:3].T
    bins=torch.bucketize(d,torch.quantile(d,torch.tensor([.25,.5,.75])))
    out=[]
    for j in range(4):
        b=bins==j
        l,h=torch.quantile(m[b],torch.tensor([.25,.75]))
        lo,hi=b&(m<=l),b&(m>h)
        out.append([int(lo.sum()),int(hi.sum()),round(float(s[lo].mean()),4),round(float(s[hi].mean()),4)])
    eff=[round(h-l,4) for _,_,l,h in out]
    print(seed,on,out,eff,np.mean(eff),flush=True)
    return dict(seed=seed,on=on,bins=out,effect=eff,mean=float(np.mean(eff)))
if __name__=='__main__':
    result=[read(s,on) for on in (True,False) for s in (23008001,23008002,23008003)]
    (dst/'rung23_surprise.json').write_text(json.dumps(result,indent=2))
