from home12 import Switch,measure12
from resume601 import *
import home12 as parent
import types
folder=cache/'mix13'
folder.mkdir(exist_ok=True)
class Mixed(Switch):
    def __init__(s,n,seed):
        super().__init__(n,seed)
        s.protected=torch.tensor(np.random.default_rng(seed+92175).permutation(n)<n//2,device=M.DEV)
        assert int(s.protected.sum())==64
    def step(s,a):
        t=s.t
        result=super().step(a)
        if t<128:
            s.store=torch.where(s.protected&(t<s.mask),s.store.clamp_min(.5),s.store)
        return result
def run():
    verify()
    net,opt,g=load(dst/'resume601_origin.pt')
    assert opt.param_groups[0]['lr']==.001 and int(opt.state[net.cell.weight_hh]['step'])==300
    log=[]
    for k in range(1,301):
        w=Mixed(128,100603+k)
        net.train()
        try:batch=M.live(net,w,g,sample=0.)
        finally:w.pool.shutdown()
        assert torch.equal(w.role,w.nextrole)
        loss=M.grow_step(net,opt,batch)
        del batch
        if k%10==0:print(k,loss['foretell'],flush=True)
        if k%50==0:
            save(folder/f'{k}.pt',600+k,net,opt,g)
            row=measure12(net,128,10200000)
            row['k']=k
            log.append(row)
            print(row,flush=True)
            (dst/'mix13_progress.json').write_text(json.dumps(log,indent=2))
    torch.save(net.state_dict(),dst/'mix13.pt')
    import home12_refit as refit
    def get(_):return net.eval(),None
    fn=types.FunctionType(refit.run.__code__,dict(vars(refit),get=get,folder=folder))
    # Clone the exact fitter with new output names; original files are read-only inputs.
    import inspect
    src=inspect.getsource(refit.run).replace('home12','mix13')
    assert 'home12' not in src
    env=dict(fn.__globals__)
    exec(src,env)
    env['run']()
if __name__=='__main__':run()
