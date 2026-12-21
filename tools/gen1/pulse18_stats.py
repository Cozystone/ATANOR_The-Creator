from pulse18 import *
from freq15_stats import ci
def directions():
    net,opt,g=origin()
    w=W.World(16,seed=181001)
    D=M.live(net,w,g,sample=0.)
    w.pool.shutdown()
    trace=[]
    old=net.judge
    def hook(h,*args,**kw):
        out=old(h,*args,**kw)
        v=torch.autograd.grad(out.sum(),net.cell.weight_hh,retain_graph=True,allow_unused=True)[0]
        trace.append([h.requires_grad,v is None])
        return out
    net.judge=hook
    M.grow_step(net,opt,D)
    assert trace and all(x==[False,True] for x in trace)
    return trace
def stats(swap):
    def read(lr):return np.load(dst/f'pulse18_{lr}_{swap}.npz')['rows'].astype(float)
    z=read(0.)
    for lr in (0.,1e-5,1e-4,.001):
        a=read(lr)
        assert np.array_equal(a[:96],z[:96])
        m=(a[:,:,0]*z[:,:,0])>0
        out=dict(survive=ci(a[-1,:,1]-z[-1,:,1]),alive=int(a[-1,:,1].sum()),changed=int((((a[:,:,4]!=z[:,:,4])&m).any(0)).sum()),head=int(a[:,:,3].sum()))
        if swap:
            y=a[96:,:,2].reshape(7,96,-1)
            v=96-(y.cumsum(1)>0).sum(1)
            keep=a[672,:,0]>0
            out.update(n=int(keep.sum()),early=v[:3,keep].mean(),late=v[-3:,keep].mean(),speed=ci(v[:3,keep].mean(0)-v[-3:,keep].mean(0)),first=ci(y[0].max(0)-z[96:192,:,2].max(0)))
        print(lr,out)
        yield out
if __name__=='__main__':
    tr=directions()
    print(len(tr))
    (dst/'pulse18_stats.json').write_text(json.dumps(dict(hooks=tr,ordinary=list(stats(0)),switch=list(stats(1))),indent=2))
