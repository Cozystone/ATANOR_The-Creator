import types, inspect
from home12_eval import get
from home12 import folder,dst,torch,hashlib,json
import joint4_collect as collect
import joint4_data as data
import vital5_strict as rule

def local(fn,**kw):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**kw),argdefs=fn.__defaults__)
def run():
    net,_=get('trainedbare')
    local_collect=collect.torch.no_grad()(local(collect.collect.__wrapped__,cache=folder))
    for seed in range(9990000,9990004):
        local_collect(net,seed)
    local(data.data,cache=folder)()
    src=inspect.getsource(rule.fit).replace('range(1,1501)','range(1,4001)').replace('regress(data,1)','regress(data,2)').replace('vital5_strict.pt','home12_refit.pt')
    assert 'vital5_strict.pt' not in src and 'home12_refit.pt' in src
    env=dict(vars(rule),birth=lambda:net,cache=folder)
    exec(src,env)
    env['fit']()
    paths=['home12.pt','home12_refit.pt']
    ids={k:hashlib.sha256((dst/k).read_bytes()).hexdigest() for k in paths}
    print(ids)
    (dst/'home12_refit.json').write_text(json.dumps(ids,indent=2))
if __name__=='__main__':run()
