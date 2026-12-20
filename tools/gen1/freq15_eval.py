"""Unassisted trajectories. Same physical state for alternate histories, no energy reset."""
from mix13_eval import get as parent,Real,room,play,twin,fork,summarize,native,events
from pair10_joint import *
def get(tag):
    if tag=='home12':return parent(tag)
    assert tag in ['freq15_0','freq15_1','freq15_3']
    net,_=make()
    for f,h in json.loads((dst/f'{tag}_refit.json').read_text()).items():
        assert hashlib.sha256((dst/f).read_bytes()).hexdigest()==h
    net.load_state_dict(torch.load(dst/f'{tag}.pt',map_location=M.DEV,weights_only=True))
    return net,model(net,dst/f'{tag}_refit.pt')

@torch.no_grad()
def run(tag,law):
    net,g=get(tag)
    out=[]
    for j in range(4):
        seed=11502000+10*j+int(law=='order')
        n=512
        w=room(n,seed,law)
        c=Real(net,n,g,'on')
        if tag!='home12':
            z=room(n,seed,law)
            d=Real(net,n,g,'on')
        rows=[]
        try:
            play(w,c,96)
            if tag!='home12':play(z,d,96)
            seen=[w.map.clone()] if law=='order' else []
            for k in range(7):
                if law=='order':
                    rng=torch.Generator(device=M.DEV).manual_seed(seed+100+k)
                    while True:
                        m=torch.rand(n,9,device=M.DEV,generator=rng).argsort(1)%3
                        if not seen:break
                        dup=(m[None]==torch.stack(seen)).all(-1).any(0)
                        if not dup.any():break
                    w.map=m
                    seen.append(m)
                else:change(w,law,seed+100+k)
                probes=[]
                if tag!='home12':
                    assert k or torch.equal(z.alive,w.alive)
                    for old,mode in [(d,'carry'),(c,'memory'),(c,'all')]:
                        b=fork(w)
                        b.store=w.store.clone()
                        if old is d:b.alive=b.alive&z.alive
                        probes.append(summarize(play(b,twin(old,mode),96)[0]))
                    play(z,d,96)
                actual=summarize(play(w,c,96)[0])
                rows.append(np.stack([actual]+probes))
            out.append(np.stack(rows))
            print(tag,law,j,actual[:,2].sum(),flush=True)
        finally:
            w.pool.shutdown()
            if tag!='home12':z.pool.shutdown()
    np.savez_compressed(dst/f'freq15_{tag}_{law}.npz',rows=np.concatenate(out,axis=2))

def ordinary(tag):
    net,g=get(tag)
    rows=[]
    for k in range(4):
        l,y=native(net,g,'on',11500000+k,512,384,None,None,True)
        ix,_,v,h=events(l)
        rows.append(np.column_stack([np.bincount(ix,h.any(1),minlength=512),np.bincount(ix,minlength=512),y]))
    np.savez_compressed(dst/f'freq15_{tag}_ordinary.npz',rows=np.concatenate(rows))
if __name__=='__main__':
    for law in sys.argv[2:]:
        if law=='ordinary':ordinary(sys.argv[1])
        else:run(sys.argv[1],law)

