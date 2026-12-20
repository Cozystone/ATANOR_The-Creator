from live11 import *

def get(tag):
    net,g=make()
    if tag=='new':
        cfg=json.loads((dst/'live11.json').read_text())
        p=dst/'live11.pt'
        assert cfg[p.name]==hashlib.sha256(p.read_bytes()).hexdigest()
        net.load_state_dict(torch.load(p,weights_only=True,map_location=M.DEV))
    return net,g

@torch.no_grad()
def test(tag,law,stable=False):
    net,g=get(tag)
    n=256
    c=Real(net,n,g,'on')
    w=room(n,10102200+(law=='order'),law)
    results=[]
    try:
        play(w,c,96,True)
        for k in range(7):
            seed=10102300+k
            if not stable:change(w,law,seed)
            rows=[]
            for mode in (['carry'] if stable else ['carry','memory','all','block']):
                b=fork(w)
                if stable:change(b,law,seed)
                if stable and law=='color':
                    # match target mapping exactly, regardless of previous rotations
                    for j in range(k):change(b,law,10102300+j)
                y,_=play(b,twin(c,mode),96)
                rows.append(y)
            results.append(torch.stack(rows))
            print(tag,law,stable,k,[round(float(a[:,:,4].any(1).float().mean()),3) for a in rows],flush=True)
            if k<6:play(w,c,96,True)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'live11_{tag}_{law}_{int(stable)}.npz',log=torch.stack(results).numpy())

def preservation(tag):
    net,g=get(tag)
    rows=[]
    for k in range(4):
        l,y=native(net,g,'on',10103000+k,512,384,None,None,True)
        i,t,v,h=events(l)
        rows.append(np.column_stack([np.bincount(i,h.any(1),minlength=512),np.bincount(i,minlength=512),y]))
        print(tag,k,y.mean(),h.any(1).mean(),flush=True)
    np.savez_compressed(dst/f'live11_preserve_{tag}.npz',a=np.concatenate(rows))
if __name__=='__main__':
    for a in sys.argv[2:]:
        if a=='home':preservation(sys.argv[1])
        else:test(sys.argv[1],a.split('-')[0],'-' in a)
