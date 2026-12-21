"""One additional signal: dispersion of native immediate predictions over all actions."""
from rung25_gate import *
from rear2 import Core
def nearrows(net,v,al):
    out=[]
    for x in v[al].split(4096):
        x=x.to(M.DEV).float()
        ha=torch.cat([x[:,None,:128].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(len(x),-1,-1)],2)
        out.append(net.fore(ha,x[:,None,794:].expand(-1,9,-1))[:,:,480].std(1).cpu())
    return torch.cat(out)
def fitnear(seed):
    ns=dict(globals(),net=parent('home12')[0])
    code=inspect.getsource(fitgate.__wrapped__).replace("match(x[:,:16],x[:,16:].reshape(-1,16,4)).cpu()","nearrows(net,v,al)")
    exec(code,ns)
    with torch.no_grad():return ns['fitgate'](seed)
def thresh(s):return json.loads((dst/'rung25_nearfit.json').read_text())[s-6]['threshold']
def agent(s,mode,b,other=False):
    if mode!='D':return cls(s,mode,b,other)
    class Timed(cls(s,'old',b,other)):
        def __init__(self,*args):
            super().__init__(*args);self.threshold=thresh(s)
        def act(self,x):
            r=self.reader
            self.reader=None
            super().act(x)
            self.reader=r
            h=self.h;m=self.net
            ha=torch.cat([h[:,None].expand(-1,9,-1),self.eye.expand(len(h),-1,-1)],2)
            near=m.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
            self.opened=near.std(1)>self.threshold
            self.p=self.p+r(self.q,self.retrieved)*self.opened[:,None,None]
            z=(m.far[0].bias+h@m.far[0].weight[:,:128].T)[:,:,None]+self.p
            unit=z.tanh()
            self.j=(1-unit.square())*m.far[2].weight[:,:,None]
            return (near+(unit*m.far[2].weight[:,:,None]).sum(1)+m.far[2].bias).argmax(1)
    return Timed
def run(f,env):
    src=inspect.getsource(f).replace('24200000','25200000').replace('24260000','25210000').replace("'AB'.index","'D'.index").replace('rung24_','rung25_')
    ns=dict(env,cls=agent);exec(src,ns)
    return ns[f.__name__]
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='fit':(dst/'rung25_nearfit.json').write_text(json.dumps([fitnear(i) for i in range(2)],indent=2))
        elif t=='scene':
            for f in [scenes24.collect,scenes24.test]:run(f,vars(scenes24))('D')
        else:run(prev.life,vars(prev))('D',int(t[0]),int(t[1]))
