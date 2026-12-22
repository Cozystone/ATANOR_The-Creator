"""Evaluate only. Fixed common worlds; never write back to parent."""
from cross37_diag import *
@torch.no_grad()
def test(t):
    mode=t[:-1];i=t[-1]
    c=model('home' if mode=='home' else 'X'+i)
    assert not c.net.mem32.weight.any()
    if mode=='raw':
        c.genes.slope[0].div_(1.4);c.genes.slope[1].div_(.2)
    if mode in ('fixed','change','joint'):
        c.genes.load_state_dict(torch.load(cache/'shift40'/f'{t}.pt',weights_only=True))
    def make(n,swap=False):
        return Real(c.net,n,c.genes,'trace' if mode=='off' else 'on')
    y=seven(make,'color')
    p=probes(t,make,'own')
    w=room(N,32924000,'color')
    try:
        a=make(N)
        v,_=sw.play(w,a,384)
        z=torch.stack([v[:,:,4].amax(1),w.alive.cpu()],1).cpu().numpy()
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'shift40_{t}.npz',seq=y,own=p,general=z)
    print(t,p[:,1].mean(),y[:,:,1].mean(),y[:,-1,2].mean(),z.mean(0),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:test(t)


