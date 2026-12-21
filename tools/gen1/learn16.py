from freq15_eval import *
import copy
from assay import verify
def agent(weights=None):
    net,g=get('home12')
    if weights is not None:net.cell.load_state_dict(weights)
    return net,g

@torch.no_grad()
def probe(tag,weights,seed,n,law,extra=False):
    net,g=agent(weights)
    w=room(n,seed,'color')
    z=room(n,seed,'color')
    c,d=[Real(net,n,g,'on') for _ in range(2)]
    target=room(n,seed+10000,law)
    rows=[]
    def test(old,alive,mode='carry'):
        b=fork(target)
        b.store=target.store.clone()*alive
        b.alive=alive.clone()
        y,_=play(b,twin(old,mode),96)
        rows.append(summarize(y))
    try:
        for k in range(7):
            if k:change(w,'color',seed+20000+k)
            play(w,c,96)
            play(z,d,96)
            if k==0:
                assert torch.equal(w.store,z.store)
                test(c,w.alive)
        test(c,w.alive)
        test(d,z.alive)
        if extra:
            test(c,w.alive,'memory')
            test(c,w.alive,'all')
        return np.stack(rows)
    finally:
        for b in [w,z,target]:b.pool.shutdown()

def train():
    verify()
    base=copy.deepcopy(agent()[0].cell.state_dict())
    rng=torch.Generator(device=M.DEV).manual_seed(160714)
    def score(params):
        return np.mean([probe('train',params,160000+k,256,law)[:,:,4].mean(1)
                        for k,law in enumerate(['place','time'])],0)
    root=score(base)
    center=base
    best=0.
    log=[]
    print('root',root,flush=True)
    for k in range(8):
        delta={key:torch.randn(x.shape,generator=rng,device=x.device)*(.00015 if k%2==0 else .00045) for key,x in base.items()}
        origin=center
        for sign in (1,-1):
            trial={key:x+sign*delta[key] for key,x in origin.items()}
            v=score(trial)
            e,l,s=(v-root).tolist()
            merit=min(l,l-max(0,s),l-max(0,e))
            ok=e>=0 and s>=0 and merit>best
            if ok:center,best=trial,merit
            log.append(dict(k=k,sign=sign,scores=v.tolist(),accepted=ok,merit=merit))
            print(k,sign,v,merit,ok,flush=True)
            (dst/'learn16_train.json').write_text(json.dumps(dict(root=root.tolist(),log=log),indent=2))
        torch.save(center,dst/'learn16.pt')
    print('final',best,hashlib.sha256((dst/'learn16.pt').read_bytes()).hexdigest())
if __name__=='__main__':train()

