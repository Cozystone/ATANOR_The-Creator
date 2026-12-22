"""Paired replay of home12_refit. Only the collecting world's role schedule differs."""
from shift40 import *
from home12_refit import local,collect as sampler,data as packing,rule,inspect
folder40=cache/'shift40'
folder40.mkdir(exist_ok=True)
class Changing(sampler.World):
    def __init__(self,n,seed):
        super().__init__(n,seed)
        self.source=seed
    def step(self,a):
        if self.t in (96,192,288):sw.change(self,'color',self.source+1000+self.t//96-1)
        return super().step(a)
def fit(t):
    i=int(t[-1])
    net=model('X'+str(i)).net
    out=folder40/f'{t}.pt'
    if out.exists():return
    tmp=folder40/t
    tmp.mkdir(exist_ok=True)
    world=Changing if t.startswith('change') else sampler.World
    run=torch.no_grad()(local(sampler.collect.__wrapped__,cache=tmp,World=world))
    for j in range(4):
        seed=40010000+10*i+j
        run(net,seed)
        (tmp/f'joint4_{seed}.pt').replace(tmp/f'joint4_{9990000+j}.pt')
    local(packing.data,cache=tmp)()
    src=inspect.getsource(rule.fit).replace('range(1,1501)','range(1,4001)').replace('regress(data,1)','regress(data,2)').replace('505)',str(40505+i)+')').replace('vital5_strict.pt',out.name)
    assert 'vital5_strict' not in src and '4001' in src
    env=dict(vars(rule),birth=lambda:net,cache=tmp,dst=folder40)
    exec(src,env)
    env['fit']()
    state=torch.load(out,weights_only=True)
    assert all(torch.isfinite(v).all() for v in state.values())
    print('done',t,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:
        fit(t)
        test(t)
