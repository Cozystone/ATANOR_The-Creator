"""Only the eligibility of training rows changes. Never select by agreement."""
import rung23_repeat as base
from rung23_transfer import *
def stable(seed):
    a=base.pack(seed)
    rows=np.load(dst/f'rung23_sign{seed}.npz')['rows']
    assert np.array_equal(rows[:,2]>=0,a[:,-1].cpu().numpy().astype(bool))
    assert np.array_equal(rows[:,5],(a[:,785]>0).cpu().numpy())
    mask=(rows[:,2]>=0)&(rows[:,3]==0)
    return a[torch.as_tensor(mask,device=a.device)]
def train():
    ns=dict(vars(base),pack=stable)
    exec(inspect.getsource(base.train).replace('seed+4','seed+6'),ns)
    for i in (0,1):ns['train'](i)
def prepare():
    ds=[key22b.scenes(24061000+i) for i in range(9)]
    assert sum(len(x) for x,_ in ds)>=2048
    torch.save(ds,cache/'rung23_b4.pt')
def test():
    ns=globals().copy()
    for f in (scenes,run):
        exec(inspect.getsource(f).replace("rung23_b.pt","rung23_b4.pt").replace("seed in range(2)","seed in (6,7)"),ns)
    ns['scenes']()
    for i in (6,7):
        for law in ('color','mirror'):ns['run'](i,law)
@torch.no_grad()
def color(tag):
    net,g=parent('home12')
    cls=Real if tag=='home' else bind(int(tag[0]),tag[1:])
    out=[]
    for j in range(4):
        log,y=factory(native.__wrapped__,Core=cls)(net,g,'on',24062000+j,512,384,None,None,True)
        i,_,win,h=events(log)
        out.append(np.column_stack([y,np.bincount(i,h.any(1),minlength=512),np.bincount(i,minlength=512)]))
    z=np.concatenate(out)
    np.savez_compressed(dst/f'rung23_stable_{tag}.npz',rows=z)
    print(tag,z[:,1].sum()/z[:,2].sum(),z[:,0].mean(),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t in ('train','prepare','test'):globals()[t]()
        else:color(t)
