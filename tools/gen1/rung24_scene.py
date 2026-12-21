from rung24_match import *
def collect(mode):
    fn=inspect.getsource(key22b.scenes.__wrapped__).replace('n=256','n=512')
    ns=dict(vars(key22b));exec(fn,ns)
    ds=[ns['scenes'](24260000+100*('AB'.index(mode))+i) for i in range(5)]
    x=torch.cat([a for a,_ in ds])[:2048]
    assert len(x)==2048
    torch.save((x,ds[0][1]),cache/f'rung24_{mode}_B.pt')
@torch.no_grad()
def test(mode):
    x,drain=torch.load(cache/f'rung24_{mode}_B.pt',map_location=M.DEV,weights_only=True)
    for law in ('color','mirror'):
        for b in (0,1):
            t=[]
            for m,s,swap in [('home',6,False),('old',6,False),('old',7,False),(mode,6,False),(mode,6,True),(mode,7,False),(mode,7,True)]:
                q,S,a,y=scene_log(cls(s,m,b,swap),x,drain,law)
                t.append(((a==4)==y.bool()).reshape(4,-1))
            z=torch.stack(t,2).cpu().numpy()
            print(mode,law,b,z.mean((0,1)),flush=True)
            np.savez_compressed(dst/f'rung24_scene{mode}{b}{law}.npz',rows=z)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if len(t)==1:collect(t)
        else:test(t[0])
