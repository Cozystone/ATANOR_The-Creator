"""Read-only transfer from shared prefixes. Includes a within-five permutation."""
import forks,diagnose
from route import Route
from readout import ci
from forks import *

def fresh():
    forks.cache=diagnose.cache=cache.with_name(cache.name+'_second')
    if 'collect' in sys.argv:
        source=Path(forks.__file__).read_text(encoding='utf-8-sig')
        # Same published sampler, disjoint rooms.
        exec(compile(source.replace('731200+j','741200+j'),forks.__file__,'exec'),forks.__dict__)
        forks.run()

@torch.no_grad()
def measure():
    rows=[]
    forecasts=[]
    for s,v,m in diagnose.batches():
        lg=s[-1,m,497:506]
        acts=[lg[:,:5].argmax(1)]
        for name in ['route','simple']:
            org=Route(len(v),name)
            losses=[]
            for t,row in enumerate(s):
                raw=row[:,497:506]
                out=org.score(row[:,:497],raw)
                if name=='route' and t>=32 and t+5<len(s):
                    a=s[t+1,:,482:491].argmax(1)
                    y=s[t+1:t+6,:,480].sum(0)
                    b=org.f/org.count
                    avg=org.f.sum(1)/org.count.sum(1)
                    pred=torch.stack([avg,b[org.i,a],b[org.i,(a-1)%9]],1)
                    losses.append((pred-y[:,None]).square())
            if losses:
                forecasts.append(torch.stack(losses).mean(0)[m].cpu().numpy())
            d=out[m]-lg
            acts.append(out[m,:5].argmax(1))
            if name=='route':
                acts.extend([(lg+d.roll(1,1))[:,:5].argmax(1),(lg[:,:5]+d[:,:5].roll(1,1)).argmax(1)])
        rows.append(torch.cat([v[m],torch.stack(acts,1)],1).cpu().numpy())
    r=np.concatenate(rows)
    file='fresh' if 'fresh' in sys.argv else 'replay'
    np.savetxt(dst/(file+'.csv'),np.c_[r,np.concatenate(forecasts)],delimiter=',',fmt='%.10g',header='v0,v1,v2,v3,v4,base,route,wrong,within5,simple,blindMSE,chosenMSE,wrongMSE')
def summary(file):
    r=np.loadtxt(dst/(file+'.csv'),delimiter=',')
    v=r[:,:5]
    a=r[:,5:10].astype(int)
    gap=v.max(1,keepdims=True)-np.take_along_axis(v,a,axis=1)
    g=gap/(v.max(1)-v.mean(1))[:,None]
    print(file,len(v),'hit,regret,changed,better,worse')
    print(np.array([(gap==0).mean(0),g.mean(0),(a!=a[:,:1]).sum(0),(g<g[:,:1]).sum(0),(g>g[:,:1]).sum(0)]))
    print('regret reduction vs base, wrong, within5, simple',[ci(g[:,j]-g[:,1]) for j in [0,2,3,4]])
    print('forecast MSE',r[:,-3:].mean(0),ci(r[:,-3]-r[:,-2]))
if __name__=='__main__':
    if 'fresh' in sys.argv:fresh()
    measure()
    summary('fresh' if 'fresh' in sys.argv else 'replay')
