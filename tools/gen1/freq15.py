from home12 import Switch,measure12
from resume601 import *
import sys,inspect
class Triple(Switch):
    def __init__(s,n,seed,peer='none'):
        super().__init__(n,seed,peer)
        r=np.random.default_rng(seed+817)
        s.more=[]
        role=s.nextrole
        for start in (161,257):
            cut=r.integers(start,start+32,n)
            role=(role+torch.tensor(r.integers(1,3,(n,1)),device=M.DEV))%3
            s.more.append((start,cut,torch.tensor(cut,device=M.DEV),role,role.argmin(1).cpu().numpy()))
    def step(s,a):
        for start,cut,mask,role,food in s.more:
            if start<=s.t<start+32:
                s.role=torch.where((mask==s.t)[:,None],role,s.role)
                s.val=s.effects[s.role]
                s.food=np.where(cut==s.t,food,s.food)
        return super().step(a)

def monitor(net):
    w=Triple(128,10200000)
    history=[]
    try:M.roll(net,w,beat=lambda b:history.append(torch.stack([b.al,w.meals],1)))
    finally:w.pool.shutdown()
    z=torch.stack(history,1).cpu().numpy()
    i=np.arange(128)
    return [[int(z[i,t,0].sum()),int((z[i,t+63,1]>z[i,t-1,1]).sum())] for t in [w.cut]+[p[1] for p in w.more]]

def run(n):
    verify()
    tag='freq15_'+str(n)
    folder=cache/tag
    folder.mkdir(exist_ok=True)
    net,opt,g=load(dst/'resume601_origin.pt')
    assert opt.param_groups[0]['lr']==.001 and int(opt.state[net.cell.weight_hh]['step'])==300
    log=[]
    for k in range(1,301):
        w={0:W.World,1:Switch,3:Triple}[n](128,seed=150600+k,peer='none')
        net.train()
        try:batch=M.live(net,w,g,sample=0.)
        finally:w.pool.shutdown()
        if n:assert torch.equal(w.role,w.nextrole if n==1 else w.more[-1][3])
        loss=M.grow_step(net,opt,batch)
        del batch
        if k%10==0:print(n,k,loss['foretell'],flush=True)
        if k%50==0:
            save(folder/f'{k}.pt',600+k,net,opt,g)
            row=measure12(net,128,10200000)
            row.update(k=k,triple64=monitor(net))
            log.append(row)
            print(n,row,flush=True)
            (dst/f'{tag}_progress.json').write_text(json.dumps(log,indent=2))
    torch.save(net.state_dict(),dst/f'{tag}.pt')
    import home12_refit as refit
    env=dict(vars(refit),get=lambda _:(net.eval(),None),folder=folder)
    exec(inspect.getsource(refit.run).replace('home12',tag),env)
    env['run']()
if __name__=='__main__':run(int(sys.argv[1]))

