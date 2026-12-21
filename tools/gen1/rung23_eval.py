from rung23_fit import *
def bind(seed,mode):
    r=Read(mode=='null').to(M.DEV)
    r.load_state_dict(torch.load(dst/f'rung23_read{seed}_{int(r.null)}.pt',map_location=M.DEV,weights_only=True))
    class Candidate(Slots):
        def __init__(s,net,n,g,on):
            super().__init__(net,n,g,mode)
            s.reader=r
    return Candidate
@torch.no_grad()
def scenes():
    data=torch.load(cache/'rung23_b.pt',weights_only=True,map_location=M.DEV)
    x=torch.cat([d[0] for d in data])[:2048]
    assert all(float(d[1])==float(data[0][1]) for d in data)
    for law in ('color','mirror'):
        for seed in range(2):
            rows=[]
            for mode in ('off','on','other','nohand','null','empty'):
                q,s,a,y=scene_log(bind(seed,mode),x,data[0][1],law)
                rows.append(torch.stack([a,(a==4)==y.bool()],1).reshape(4,-1,2))
            z=torch.stack(rows,2).cpu().numpy()
            assert np.array_equal(z[:,:,1],z[:,:,5])
            print(law,seed,z[:,:,:,1].mean((0,1)),flush=True)
            np.savez_compressed(dst/f'rung23_b{seed}_{law}.npz',rows=z)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='b':scenes()
        elif tag[0].isdigit():
            cls=bind(int(tag[0]),tag[1:])
            seven(1,tag,lambda b:cls(b.net,512,b.genes,'on'))
        else:seven(1,tag)
