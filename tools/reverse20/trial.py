"""Agent never receives the role map, seed, clock, death or onset flag."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'body20'))
from route import Route
from forks import *
outdir=root/'docs/reverse20'
@torch.no_grad()
def run(net,mode,flip,seed,n=512):
    w=World(n,seed)
    if mode in ('route','simple'):agent=Route(n,mode)
    elif mode!='base':
        from doubt import Adaptive
        agent=Adaptive(n,mode)
    stats=torch.zeros(n,11,device=M.DEV)
    stats[:,3]=192
    def choose(t,lg,x,h):
        if t==192:
            stats[:,0]=w.alive
            stats[:,1]=w.meals
            stats[:,2]=w.harms
            if flip:
                w.role=2-w.role
                w.val=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)[w.role]
                w.food=w.role.argmin(1).cpu().numpy()
        if mode=='base':return lg.argmax(1)
        p=agent.score(x,lg)
        return p.argmax(1)
    def measure(b):
        if b.t>=192:
            stats[:,3]=torch.where((w.meals>stats[:,1])&(stats[:,3]==192),b.t-191.,stats[:,3])
            stats[:,4]+=(w.meals>stats[:,1])&(b.t<256)
            if b.t==255:stats[:,5]=w.harms-stats[:,2]
    M.roll(net,w,act=choose,beat=measure)
    w.pool.shutdown()
    stats[:,6]=w.alive
    stats[:,7]=w.meals-stats[:,1]
    stats[:,8]=w.harms-stats[:,2]
    if mode!='base' and hasattr(agent,'alarms'):
        stats[:,9:]=agent.alarms
    return stats.cpu().numpy()

if __name__=='__main__':
    net=next(models())[2]
    for spec in sys.argv[1:]:
        mode,cond=spec.split('_')
        rows=[]
        for j in range(4):
            rows.extend(run(net,mode,cond=='flip',3841700+j).tolist())
            print(spec,j,np.mean(rows,0).round(3),flush=True)
        (outdir/(spec+'.json')).write_text(json.dumps(rows))
