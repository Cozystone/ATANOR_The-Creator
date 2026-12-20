"""Resume check only. Evaluation uses independent per-life relocation streams."""
from resume601 import *
from assay import World
import sys
def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def check(a,b):
    for x,y in zip(a,b):
        assert equal(x.get_state() if isinstance(x,torch.Generator) else x.state_dict(),y.get_state() if isinstance(y,torch.Generator) else y.state_dict())
    assert equal(a[0].opt_far.state_dict(),b[0].opt_far.state_dict())
def assess(net,seed):
    net.eval();w=World(512,seed)
    M.roll(net,w);w.pool.shutdown()
    return torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
def audit(path):
    verify()
    origin=next(models())[2]
    a=load(path)
    assert equal(a[0].state_dict(),origin.state_dict())
    print('initial steps',*[sorted(set(int(v['step']) for v in opt.state.values())) for opt in (a[1],a[0].opt_far)],flush=True)
    print('601',grow(601,*a),flush=True)
    out=dst/'resume601_next.pt'
    save(out,601,*a)
    b=load(out);check(a,b)
    print('reload OK',flush=True)
    nxt=load(out)
    grow(602,*a)
    b=load(out);grow(602,*b)
    check(a,b);print('602 exact',flush=True)
    ys=[]
    for seed in range(9970100,9970104):
        pair=np.stack([assess(m,seed) for m in (origin,nxt[0])])
        print(seed,pair.sum(1),flush=True);ys.append(pair)
    y=np.concatenate(ys,axis=1)
    np.savez_compressed(dst/'resume601_pairs.npz',data=y)
    d=y[1,:,0].astype(float)-y[0,:,0]
    print(y.sum(1),d.mean()+np.array([-1,0,1])*1.96*d.std(ddof=1)/len(d)**.5,(d>0).sum(),(d<0).sum())
if __name__=='__main__':audit(Path(sys.argv[1]) if len(sys.argv)>1 else cache/'u600.pt')
