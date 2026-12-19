"""Shared-prefix E9 diagnostic. Local cache contains only simulated sensory streams."""
from pathlib import Path
import sys,tempfile
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tools/return20'))
from restore import *
dst=root/'docs/body20'
cache=Path(tempfile.gettempdir())/'creator_e9_9831cc81'
def metrics(v,a):
    gap=v.max(1).values-v.mean(1)
    d=v.max(1).values-v.gather(1,a[:,None]).flatten()
    return torch.stack([(d==0).float(),d/gap],1)
@torch.no_grad()
def run(start=731200):
    cache.mkdir(exist_ok=True)
    net=next(models())[2]
    total=0
    n=384
    for j in range(16):
        T=[90,120,155,180][j%4]
        W.L=T+20
        v=[]
        for k in range(5):
            w=World(n,start+j)
            trace=[]
            def act(t,lg,x,h):
                if not k and t<=T:trace.append(torch.cat([x,lg,h],1))
                if t==T:
                    if not k:trace.append(w.alive.clone())
                    else:assert torch.equal(x,history[-1,:,:x.size(1)])
                return torch.full_like(lg[:,0],k,dtype=torch.long) if T<=t<T+5 else lg.argmax(1)
            def beat(b):
                if b.t>=T:changes.append(b.r)
            changes=[]
            M.roll(net,w,act=act,beat=beat)
            w.pool.shutdown()
            if not k:live=trace.pop();history=torch.stack(trace)
            v.append(torch.where(w.alive,sum(changes),-2.))
        v=torch.stack(v,1)
        m=live&(v.std(1)>1e-4)
        scores=history[-1,:,497:506]
        assert history.size(2)==497+9+128
        torch.save((history.cpu(),v.cpu(),m.cpu()),cache/f'{j}.pt')
        total+=int(m.sum())
        print(j,total,metrics(v[m],scores[m,:5].argmax(1)).mean(0).tolist(),flush=True)
        if total>=1200:break
    (cache/'count').write_text(str(j+1))
if __name__=='__main__':run()

