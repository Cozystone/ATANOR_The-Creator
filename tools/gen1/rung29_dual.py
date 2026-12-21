"""P diagnostic extension. Add hidden state projection to address only."""
import rung29 as single
from rung29 import *
def key(q,h,slow):
    return torch.cat([F.normalize(q),F.normalize(slow.key(h))],1)
class Both(Auto):
    def __init__(self,n,slow,cut):
        super().__init__(n,slow,cut)
        self.keys=self.keys.repeat(1,1,2)
        self.literal=True
    def write(self,q,last,r):
        # Auto writes same value as L, change the address dimension only.
        return write_key(self,q,last,r)
ns=globals().copy()
import textwrap
src=textwrap.dedent(inspect.getsource(Auto.write)).replace('def write(', 'def write_key(').replace('None],q[:,None],self.keys','None],self.address[:,None],self.keys')
assert 'self.address' in src
exec(src,ns);write_key=ns['write_key']
@torch.no_grad()
def replay(v,u,net,g):
    bank=Both(512,Slots(net,512,g).slow,0)
    keys=v[:,:,128:144].to(M.DEV).float();y=u[:,:,1].to(M.DEV);h=v[:,:,:128].to(M.DEV).float()
    out=[]
    for t in range(384):
        q=keys[:,t]
        bank.address=key(q,h[:,t],bank.slow)
        out.append(bank.read(bank.address))
        bank.write(q,None,y[:,t])
    return torch.stack(out,1).flatten(2).cpu()
def train(s):
    src=inspect.getsource(single.train).replace('rung29_fit','rung29_dual')
    env=globals().copy()
    # Keep replay binding inside the nested training function.
    exec(src,env);env['train'](s)
def actor(tag,b,other=False):
    if tag[0]!='P':return single.actor(tag,b,other)
    s=int(tag[1])
    class Dual(single.actor('L'+tag[1],b)):
        def __init__(self,net,n,g,on):
            super().__init__(net,n,g,on)
            self.bank=Both(n,self.slow,0)
            self.threshold=json.loads((dst/f'rung29_dual{s}.json').read_text())['threshold']
            self.fn=raw(s,'old',net)
        def act(self,x):
            def read_now(q,unused):
                self.bank.address=key(q,self.h,self.slow)
                return self.fn(q,self.bank.read(self.bank.address,other))
            self.reader=read_now
            return super().act(x)
    return Dual
def scene(tag,b,law):
    import rung29_scene as sc
    env=dict(vars(sc),column=factory(sc.column,actor=actor))
    src=inspect.getsource(sc.test).replace('bank.keys,clone.q[:,None]','bank.keys,bank.address[:,None]')
    exec(src,env);env['test'](tag,b,law)
def quiet():
    import rung29_quiet as qc
    src=inspect.getsource(qc.quiet).replace("in 'KL'","in 'P'").replace('a=c.bank.read(q);t=c.bank.read(q,True)','c.bank.address=key(q,x[:,665:793],c.slow);a=c.bank.read(c.bank.address);t=c.bank.read(c.bank.address,True)').replace('rung29_quiet','rung29_pquiet')
    env=dict(vars(qc),actor=actor,key=key)
    exec(src,env);env['quiet']()
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t.startswith('fit'):train(int(t[-1]))
        elif t=='quiet':quiet()
        elif t=='scene':
            for law in ('time','color','mirror','place','same'):
                for b in (0,1):
                    for s in '678':scene('P'+s,b,law)
        else:factory(single.life,actor=actor)(t[:-2],int(t[-2]),int(t[-1]))
