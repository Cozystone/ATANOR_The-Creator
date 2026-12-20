"""New cohort. Reuse frozen fitting procedures with disjoint local artifacts."""
from joint4 import *
from joint4_turn import Changes,load,save
import joint4_collect as C,joint4_data as D,joint4_train as T
from due_order import events
from pathlib import Path
work=cache/'turn_joint'
work.mkdir(exist_ok=True)
def grown():
    return load(cache/'joint4_turn1.0.pt')[0].eval()
def fit():
    C.cache=D.cache=T.cache=work
    T.birth=grown
    net=grown()
    for seed in range(9990000,9990004):
        C.World=lambda n,k:Changes(n,k+400,1.)
        C.collect(net,seed)
    D.data()
    # Same fitting objective. Continue three times as long.
    import inspect
    src=inspect.getsource(T.train).replace('range(601)','range(1801)').replace('100,300,600','600,1200,1800').replace('1.5,2.5','2.5,3.5')
    ns=vars(T).copy()
    exec(src,ns)
    ns['train']()
def assess(tag,arm,seed,n):
    net=grown()
    m=model(net,work/f'joint4_{tag}.pt')
    l,y=run(net,m,arm,seed,n)
    i,t,v,r=events(l)
    print(tag,arm,seed,y.mean(),r.any(1).mean(),flush=True)
    np.savez_compressed(cache/f'joint4_{tag}-{arm}_{seed}.npz',log=l,y=y)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:
        for tag in sys.argv[1:]:assess(tag,'on',9990500,256)
