"""E: fit high-dispersion gate by empirical reduction in scalar prediction error."""
from rung25_near import *
import rung25_near as old
import rung25_switch as sw

@torch.no_grad()
def train(seed):
    net,g=parent('home12')
    r=base(seed+6,'old',net)
    rows=[]
    for rnd in (1,3):
        for j in range(4):
            v,u=torch.load(directory(rnd,seed)/f'{j}.pt',map_location='cpu',weights_only=True)
            al=u[:,:,2]>0
            target=u[:,:,1].clone()
            for h in reversed(range(383)):
                target[:,h]+=M.R.FADE*target[:,h+1]*al[:,h+1]
            for x,t,a in zip(v[al].split(4096),target[al].split(4096),u[al][:,0].split(4096)):
                x=x.to(M.DEV).float();a=a.to(M.DEV).long()
                ha=torch.cat([x[:,None,:128].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(len(x),-1,-1)],2)
                n=net.fore(ha,x[:,None,794:].expand(-1,9,-1))[:,:,480]
                z=F.linear(x[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+x[:,208:784].reshape(-1,64,9)
                d=r(x[:,128:144],x[:,144:208])
                def err(p):
                    y=score(n,p,net.far[2].weight[:,:,None])+net.far[2].bias
                    return (y.gather(1,a[:,None]).flatten().cpu()-t).square()
                rows.append(torch.stack([n.std(1).cpu(),err(z),err(z+d)],1))
    x=torch.cat(rows).double()
    a=x[x[:,0].argsort(descending=True)]
    gain=(a[:,1]-a[:,2]).cumsum(0)
    gain[:-1][a[:-1,0]==a[1:,0]]=-torch.inf
    count=int(torch.cat([torch.zeros(1),gain]).argmax())
    threshold=0. if count==len(a) else (float(a[count-1:count+1,0].mean()) if count else float(a[0,0]))
    opened=x[:,0]>threshold
    assert count==int(opened.sum())
    result=dict(seed=seed,n=len(a),threshold=threshold,open=count,off=float(x[:,1].mean()),always=float(x[:,2].mean()),gated=float(torch.where(opened,x[:,2],x[:,1]).mean()))
    print(result,flush=True);return result
def threshold(s):return json.loads((dst/'rung26_fit.json').read_text())[s-6]['threshold']
def agent(s,mode,b,other=False):
    return factory(old.agent,thresh=threshold)(s,'D' if mode=='E' else mode,b,other)
def execute(f,env,*args):
    src=inspect.getsource(f).replace('24200000','26100000').replace('24260000','26110000').replace("'AB'.index","'E'.index").replace('rung24_','rung26_').replace('25220000','26120000').replace('rung25_switch','rung26_switch')
    ns=dict(env,cls=agent,agent=agent);exec(src,ns)
    ns[f.__name__](*args)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='fit':(dst/'rung26_fit.json').write_text(json.dumps([train(i) for i in range(2)],indent=2))
        elif t=='scene':
            for f in [scenes24.collect,scenes24.test]:execute(f,vars(scenes24),'E')
        elif t.startswith('s'):execute(sw.evaluate,vars(sw),'E',int(t[1]),int(t[2]))
        else:execute(prev.life,vars(prev),'E',int(t[0]),int(t[1]))
