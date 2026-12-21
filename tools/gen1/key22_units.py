from key22 import *
import csv
@torch.no_grad()
def audit(mean=None):
    net,g=parent('home12')
    assert net.skp==0
    n=256
    w=room(n,22710000,'color')
    c=Real(net,n,g,'on')
    keep=1-torch.eye(128,device=M.DEV)
    keep=torch.cat([torch.ones_like(keep[:1]),keep])
    hs=[];marg=[];flips=[];batch=[];idx=[]
    def flush():
        if not batch:return
        h,p,a=[torch.cat(z) for z in zip(*batch)]
        batch.clear()
        for u,v,z in zip(h.split(64),p.split(64),a.split(64)):
            b=len(u)
            masked=u[:,None]*keep[None]
            if mean is not None:masked+=mean[None,None,:]*(1-keep[None])
            hh=torch.cat([masked[:,:,None].expand(-1,-1,9,-1),c.eye.expand(b,129,9,-1)],3)
            near=(net.pre[0](hh).tanh()*net.pre[2].weight[480]).sum(-1)+net.pre[2].bias[480]
            unit=((net.far[0].bias+masked@net.far[0].weight[:,:128].T)[:,:,:,None]+v[:,None]).tanh()
            y=near+(unit*net.far[2].weight[:,:,None]).sum(2)+net.far[2].bias
            ac=y.argmax(2)
            idx.append((ac[:,0]!=z).cpu())
            flips.append((ac[:,1:]!=ac[:,:1]).cpu())
            delta=y[:,1:]-y[:,:1]
            marg.append((delta-delta.mean(-1,keepdim=True)).abs().mean(-1).cpu())
    try:
        for t in range(1152):
            if t and t%144==0:change(w,'color',22710100+t)
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone()
            hs.append(c.h[al].cpu())
            if t%8==0 and al.any():batch.append((c.h[al],c.p[al],a[al]))
            if len(batch)>=8:flush()
            dr,_,_=w.step(a);c.observe(a,al,dr)
        flush()
    finally:w.pool.shutdown()
    h=torch.cat(hs).double()
    y=torch.cat(marg).mean(0)
    f=torch.cat(flips)
    sd=h.std(0)
    dead=(sd<.001)&(y<1e-5)&(~f.any(0))
    eig=torch.linalg.eigvalsh(torch.cov(h.T))
    print(len(h),len(f),torch.cat(idx).sum().item(),int(dead.sum()),int(f.any(0).sum()),float(eig.sum()**2/eig.square().sum()))
    for z in [sd,y,f.float().mean(0)]:print(float(z.min()),float(z.median()),float(z.max()))
    with (dst/('key22_units.csv' if mean is None else 'key22_mean.csv')).open('w',newline='') as fp:
        wr=csv.writer(fp);wr.writerow(['unit','variance','centered_score_MAE','flip_count','probes','inactive'])
        for i in range(128):wr.writerow([i,float(sd[i]**2),float(y[i]),int(f[:,i].sum()),len(f),int(dead[i])])
    return h.mean(0).float().to(M.DEV)
if __name__=='__main__':audit(audit())

