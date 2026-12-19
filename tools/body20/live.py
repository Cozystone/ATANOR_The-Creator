from forks import *

@torch.no_grad()
def life(net,mode,seed,n,cut='none'):
    w=World(n,seed)
    if mode!='base':
        from organ import Organ
        organ=Organ(n,mode)
    beats=torch.zeros_like(w.store)
    changed=beats.clone()
    def act(t,lg,x,h):
        if cut=='history':
            lg=M.logits9(net,net.cell(x,torch.zeros_like(h)),x)
        elif cut=='far':
            ha=torch.cat([h[:,None].expand(-1,9,-1),torch.eye(9,device=x.device).expand(n,-1,-1)],2)
            lg=net.fore(ha,x[:,None].expand(-1,9,-1))[...,M.R.FELT]
        a=lg.argmax(1)
        b=a if mode=='base' else organ.score(x,lg).argmax(1)
        beats.add_(w.alive)
        changed.add_(w.alive&(a!=b))
        return b
    M.roll(net,w,act=act)
    w.pool.shutdown()
    return torch.stack([w.alive.float(),beats,w.meals,w.harms,changed],1).cpu().numpy()

if __name__=='__main__':
    net=next(models())[2]
    seed=int((dst/'seed').read_text())
    for spec in sys.argv[1:]:
        mode,_,cut=spec.partition('-')
        rows=[]
        for j in range(4):
            rows.extend(life(net,mode,seed+j,512,cut).tolist())
            print(spec,j,np.mean(rows,0),flush=True)
        (dst/(spec+'.json')).write_text(json.dumps(rows))
