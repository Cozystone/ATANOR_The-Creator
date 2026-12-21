"""Only at the query beat: clone identical histories with gate opened or closed."""
from rung29_scene import *
@torch.no_grad()
def force(tag,law):
    src=inspect.getsource(test).replace('def test(', 'def run(').replace("([False] if tag=='home' else [False,True])","[False]")
    src=src.replace('                groups.append(correct)', '''                pair=[]
                for cut in [-1.,float('inf')]:
                    twin=copy.copy(c)
                    for name,v in vars(c).items():
                        if torch.is_tensor(v):setattr(twin,name,v.clone())
                    twin.threshold=cut
                    pair.append((twin.act(z)==4)==bool(y))
                assert torch.equal(correct,torch.where(clone.opened,pair[0],pair[1]))
                groups.append(torch.stack([clone.opened,correct,*pair],1))''')
    ns=globals().copy()
    exec(src.split('    print(tag')[0]+'    return z.squeeze(2)',ns)
    rows=ns['run'](tag,0,law)
    old=np.load(dst/f'rung29_b{tag}_0{law}.npz')['rows'][:,:,0]
    assert np.array_equal(rows[:,:,1],old)
    np.savez_compressed(dst/f'rung29_force{tag}_{law}.npz',rows=rows)
    x=rows.reshape(-1,4)
    print(tag,law,x.mean(0),x[~x[:,0],2:].mean(0),flush=True)
if __name__=='__main__':
    for law in ('color','mirror'):
        for tag in ('L6','L7','L8'):force(tag,law)
