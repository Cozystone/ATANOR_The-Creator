"""A scalar split learned by minimising prediction error in absolute felt change."""
from rung25_sep import *
import rung24_match as prev
import rung24_scene as scenes24
def match(q,s):
    return (F.normalize(q)[:,None]@F.normalize(s.flatten(1)).view_as(s)).square().sum((1,2))
@torch.no_grad()
def fitgate(seed):
    rows=[]
    for rnd in (1,3):
        for j in range(4):
            v,u=torch.load(directory(rnd,seed)/f'{j}.pt',map_location='cpu',weights_only=True)
            al=u[:,:,2]>0
            x=v[:,:,128:208][al].to(M.DEV).float()
            rows.append(torch.stack([match(x[:,:16],x[:,16:].reshape(-1,16,4)).cpu(),u[:,:,1][al].abs()],1))
    a=torch.cat(rows).numpy().astype(float)
    order=np.argsort(a[:,0]);g,y=a[order].T
    ends=np.where(g[1:]>g[:-1])[0]+1
    c=y.cumsum()[ends-1];total=y.sum()
    hi=(total-c)/(len(g)-ends);lo=c/ends
    gain=(hi-lo)*np.sqrt(ends*(len(g)-ends))
    i=gain.argmax()
    assert gain[i]>0
    threshold=(g[ends[i]-1]+g[ends[i]])/2
    print(seed,len(g),threshold,lo[i],hi[i],(g>threshold).mean(),flush=True)
    return dict(n=len(g),threshold=threshold,low=lo[i],high=hi[i],open=float((g>threshold).mean()))
class Gate(nn.Module):
    def __init__(self,r,t):
        super().__init__();self.r=r;self.t=t
    def forward(self,q,s):
        return self.r(q,s)*(match(q,s)>self.t)[:,None,None]
def reader(seed,mode,net):
    if mode=='old':return base(seed,mode,net)
    t=json.loads((dst/'rung25_fit.json').read_text())[seed-6]['threshold']
    return Gate(base(seed,'old',net),t)
prev.reader=reader
def call(src,env):
    s=inspect.getsource(src).replace('24200000','25100000').replace('24260000','25110000').replace("'AB'.index","'C'.index").replace('rung24_','rung25_')
    ns=dict(env);exec(s,ns)
    return ns[src.__name__]
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='fit':(dst/'rung25_fit.json').write_text(json.dumps([fitgate(i) for i in range(2)],indent=2))
        elif t=='scene':
            for f in [scenes24.collect,scenes24.test]:call(f,vars(scenes24))('C')
        else:call(prev.life,vars(prev))('C',int(t[0]),int(t[1]))
