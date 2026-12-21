import rung24 as diag
from rung24 import *
from rung23_stats import report
class Match(nn.Module):
    def __init__(self,r):
        super().__init__();self.r=r
    def forward(self,q,s):
        # fraction of trace energy along the query, zero on empty input
        v=F.normalize(s.flatten(1)).view_as(s)
        g=(F.normalize(q)[:,None]@v).square().sum(2)
        return self.r(q,s)*g[:,:,None]
def reader(seed,mode,net):
    if mode=='A':return Match(base(seed,'old',net))
    if mode=='B':
        r=Read().to(M.DEV)
        r.load_state_dict(torch.load(dst/f'rung24_B{seed}.pt',map_location=M.DEV,weights_only=True))
        return r
    return base(seed,'old',net)
base=diag.reader
def cls(seed,mode,block,other=False):
    class Agent(Slots):
        def __init__(self,net,n,g,on):
            super().__init__(net,n,g,'other' if other else 'on')
            self.block=bool(block)
            if mode!='home':self.reader=reader(seed,mode,net)
    return Agent
def audit(mode):
    for b in (0,1):
        v=torch.load(cache/f'rung24base{b}.pt',map_location='cpu',weights_only=True)
        out=[factory(diag.analyze.__wrapped__,reader=reader)(v,s,mode) for s in (6,7)]
        (dst/f'rung24_{mode}{b}.json').write_text(json.dumps(out))
@torch.no_grad()
def life(mode,b,s):
    net,g=parent('home12');out=[]
    for j in range(4):
        seed=24200000+1000*('AB'.index(mode[0]) if mode!='home' else 0)+j
        arm='home' if s==0 else mode
        log,y=factory(native.__wrapped__,Core=cls(s,arm,b))(net,g,'on',seed,512,384,None,None,True)
        i,_,_,h=events(log)
        out.append(np.column_stack([y,np.bincount(i,h.any(1),minlength=512),np.bincount(i,minlength=512)]))
    z=np.concatenate(out)
    print(mode,b,s,z[:,1].sum()/z[:,2].sum(),z[:,0].mean(),flush=True)
    np.savez_compressed(dst/f'rung24_life{mode}{b}{s}.npz',rows=z)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if len(tag)==1:
            with torch.no_grad():audit(tag)
        else:life(tag[0],int(tag[1]),int(tag[2]))
