"""Reproduce the original reach opportunity denominator, distinct from any meal."""
from shift40 import *
import time
@torch.no_grad()
def general(t):
    c=model('X'+t[-1])
    if t.startswith('raw'):
        c.genes.slope[0].div_(1.4);c.genes.slope[1].div_(.2)
    else:c.genes.load_state_dict(torch.load(cache/'shift40'/f'{t}.pt',weights_only=True))
    log,y=prev.native(c.net,c.genes,'on',32924000,N,384,None,None,True)
    i,_,_,h=prev.events(log)
    g=np.column_stack([y,np.bincount(i,h.any(1),minlength=N),np.bincount(i,minlength=N)])
    assert np.array_equal(y,np.load(dst/f'shift40_{t}.npz')['general'][:,1])
    np.save(dst/f'shift40_reach{t}.npy',g)
    print(t,g[:,0].mean(),g[:,1].sum()/g[:,2].sum(),flush=True)
if __name__=='__main__':
    start=time.monotonic()
    for t in [f'raw{i}' for i in range(5)]+[f'{k}{i}' for i in range(5) for k in ('fixed','change')]:
        if (dst/f'shift40_reach{t}.npy').exists():continue
        while not (dst/f'shift40_{t}.npz').exists():
            if time.monotonic()-start>3600:raise TimeoutError(t)
            time.sleep(4)
        general(t)
