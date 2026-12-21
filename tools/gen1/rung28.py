"""Paired arms: frozen F, remove trace normalization G, refit H, automatic J."""
import rung27 as old27
from rung28_seed import *
def raw(s,mode,net):
    r=read(s,mode,net)
    def apply(q,m):
        y=r.key(F.normalize(q))*r.trace(m.flatten(1))
        return r.out(16*y).view(-1,64,9)
    return apply
@torch.no_grad()
def fit(s):
    if s==8:
        f=factory(old27.fitwrite.__wrapped__,base=read,threshold=gate)(2)
    else:f=json.loads((dst/'rung27_fit.json').read_text())[s-6]
    # Same-action error improvement on a continuous sensory recurrence weight,
    # computed independently of each competing cutoff. No world labels.
    src=inspect.getsource(old27.fitwrite).replace('losses=[]','''weights=[]
    for q,use,dr,(i,t),n,z,a,y in batches:
        sim=F.normalize(q,dim=2)@F.normalize(q,dim=2).transpose(1,2)
        sim=sim.clamp_min(0).tril(-1)*use[:,None,:]
        weights.append(sim.amax(2)[i,t])
    losses=[]''').replace('for q,use,dr,(i,t),n,z,a,y in batches:\n            ok','for weight,(q,use,dr,(i,t),n,z,a,y) in zip(weights,batches):\n            ok').replace('loss+=(pred.gather(1,a[:,None]).flatten()-y).square().double().sum()', '''off=score(n,z,net.far[2].weight[:,:,None])+net.far[2].bias
            err=lambda p:(p.gather(1,a[:,None]).flatten()-y).square()
            loss+=((err(pred)-err(off))*weight).double().sum()''').replace('sum(len(b[-1]) for b in batches)','sum(w.sum().item() for w in weights)')
    ns=dict(globals(),base=raw,threshold=gate);exec(src,ns)
    h=ns['fitwrite'](s-6)
    (dst/f'rung28_fit{s}.json').write_text(json.dumps(dict(F=f,H=h),indent=1))
class Auto(Four):
    def write(self,q,last,r):
        # Every nonzero change of integrity. No motor or event labels.
        use=r!=0
        value=self.slow.slow_rate.sigmoid()*q[:,:,None]*self.slow.wv2(r[:,None]).tanh()[:,None,:]
        if getattr(self,'literal',False):
            # Preserve the direction of the old code but length is exactly
            # the absolute internal change, except for an all-zero visual code.
            value=F.normalize(value.flatten(1),dim=1).view_as(value)*r.abs()[:,None,None]
        self.values*=self.slow.slow_keep.sigmoid()
        weak=self.values.square().sum((2,3)).masked_fill(~self.valid,-1).argmin(1)
        pick=F.one_hot(weak,4).bool()&use[:,None]
        self.values=torch.where(pick[:,:,None,None],value[:,None],self.values)
        self.keys=torch.where(pick[:,:,None],q[:,None],self.keys)
        self.valid|=pick
def actor(tag,b,other=False):
    if tag=='home':return cls(0,'home',b)
    mode=tag[0];s=int(tag[1])
    fitdata=json.loads((dst/f'rung28_fit{s}.json').read_text())
    cut=fitdata['H' if mode=='H' else 'F']['cut']
    class Runner(factory(old.agent,thresh=gate,cls=lambda *args:cls(0,'home',b))(s,'D',b)):
        def __init__(self,net,n,g,on):
            super().__init__(net,n,g,on)
            self.bank=(Auto if mode in 'JK' else Four)(n,self.slow,cut)
            self.bank.literal=mode=="K"
            fn=(read if mode=='F' else raw)(s,'old',net)
            self.reader=lambda q,unused:fn(q,self.bank.read(q,other))
        def observe(self,a,al,dr):
            super().observe(a,al,dr)
            self.bank.write(self.q,self.last,self.r)
    return Runner
@torch.no_grad()
def live(tag,b,switch):
    net,g=parent('home12');data=[]
    for j in range(4):
        seed=28100000+switch*20000+j
        A=actor(tag,b)
        if switch:
            w=room(512,seed,'color');c=A(net,512,g,'on')
            try:
                sw.play(w,c,96);sw.change(w,'color',seed+100)
                y,_=sw.play(w,c,288)
                data.append(y[:,:,4].amax(1).cpu().numpy()[:,None])
            finally:w.pool.shutdown()
            del w,c
        else:
            log,y=factory(prev.native.__wrapped__,Core=A)(net,g,'on',seed,512,384,None,None,True)
            i,_,_,h=prev.events(log)
            data.append(np.column_stack([y,np.bincount(i,h.any(1),minlength=512),np.bincount(i,minlength=512)]))
    z=np.concatenate(data)
    np.savez_compressed(dst/f'rung28_live{tag}_{b}{switch}.npz',rows=z)
    print(tag,b,switch,z.mean(0),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t.startswith('fit'):fit(int(t[-1]))
        else:live(t[:-2],int(t[-2]),int(t[-1]))


