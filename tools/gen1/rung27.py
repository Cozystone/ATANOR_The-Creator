"""Four recent writes. Fit write threshold only, keeping rung26 readout."""
import rung26 as E
from rung26 import *
def retrieve(q,keys,values,valid):
    sim=F.cosine_similarity(keys,q[:,None],dim=2).masked_fill(~valid,-2.)
    return values[torch.arange(len(q),device=q.device),sim.argmax(1)]
class Four:
    def __init__(self,n,slow,cut):
        self.slow=slow;self.cut=cut
        self.keys=torch.zeros(n,4,16,device=M.DEV)
        self.values=torch.zeros(n,4,16,4,device=M.DEV)
        self.valid=torch.zeros(n,4,device=M.DEV,dtype=torch.bool)
    def write(self,q,last,r):
        use=(last[:,4]>0)&(r.abs()>self.cut)
        delta=self.slow.write(torch.zeros_like(self.values[:,0]),q,last,r)
        self.values=self.values*self.slow.slow_keep.sigmoid()
        for name,item in [('keys',q),('values',delta),('valid',use)]:
            a=getattr(self,name)
            setattr(self,name,torch.where(use.view(-1,*([1]*(a.ndim-1))),torch.cat([item[:,None],a[:,:3]],1),a))
    def read(self,q,other=False):
        x=[self.keys,self.values,self.valid]
        return retrieve(q,*([a.roll(1,0) for a in x] if other else x))
def cutoff(s):return json.loads((dst/'rung27_fit.json').read_text())[s-6]['cut']
def agent(s,mode,b,other=False):
    if mode!='F':return E.agent(s,mode,b,other)
    class Actor(E.agent(s,'E',b,other)):
        def __init__(self,net,n,g,on):
            super().__init__(net,n,g,on)
            self.bank=Four(n,self.slow,cutoff(s))
            original=self.reader
            self.reader=lambda q,unused:original(q,self.bank.read(q,other))
        def observe(self,a,al,dr):
            super().observe(a,al,dr)
            self.bank.write(self.q,self.last,self.r)
    return Actor
@torch.no_grad()
def fitwrite(seed):
    net,g=parent('home12');slow=Slots(net,512,g).slow
    r=base(seed+6,'old',net);gate=threshold(seed+6)
    batches=[];pool=[]
    for rnd in (1,3):
        for j in range(4):
            v,u=torch.load(directory(rnd,seed)/f'{j}.pt',map_location='cpu',weights_only=True)
            al=u[:,:,2]>0;target=u[:,:,1].clone()
            for h in reversed(range(383)):target[:,h]+=M.R.FADE*target[:,h+1]*al[:,h+1]
            use=(u[:,:,0]==4)&al
            pool.append(u[:,:,1][use].abs())
            oi=torch.zeros_like(al);oi[al]=nearrows(net,v,al)>gate
            x=v[oi].to(M.DEV).float()
            ha=torch.cat([x[:,None,:128].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(len(x),-1,-1)],2)
            n=net.fore(ha,x[:,None,794:].expand(-1,9,-1))[:,:,480]
            z=F.linear(x[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+x[:,208:784].reshape(-1,64,9)
            batches.append((v[:,:,128:144].float().to(M.DEV),use.to(M.DEV),u[:,:,1].to(M.DEV),torch.where(oi.to(M.DEV)),n,z,u[:,:,0][oi].long().to(M.DEV),target[oi].to(M.DEV)))
    cuts=torch.cat([torch.zeros(1),torch.quantile(torch.cat(pool),torch.linspace(0,1,65)[1:])]).unique()
    losses=[]
    for cut in cuts.tolist():
        loss=torch.zeros((),device=M.DEV,dtype=torch.double)
        for q,use,dr,(i,t),n,z,a,y in batches:
            ok=use&(dr.abs()>cut)
            idx=(ok.long().cumsum(1)-ok.long())[i,t,None]-torch.arange(1,5,device=M.DEV)
            times=torch.where(ok)[1]
            pos=times[(idx+ok.sum(1).cumsum(0)[i,None]-ok.sum(1)[i,None]).clamp_min(0)] if len(times) else torch.zeros_like(idx)
            k=q[i[:,None],pos];f=dr[i[:,None],pos]
            val=slow.slow_rate.sigmoid()*k[:,:,:,None]*slow.wv2(f[:,:,None]).tanh()[:,:,None,:]
            val*=slow.slow_keep.sigmoid().pow((t[:,None]-pos-1).clamp_min(0))[:,:,None,None]
            val[idx<0]=0
            query=q[i,t];d=r(query,retrieve(query,k,val,idx>=0))
            pred=score(n,z+d,net.far[2].weight[:,:,None])+net.far[2].bias
            loss+=(pred.gather(1,a[:,None]).flatten()-y).square().double().sum()
        losses.append(loss.item()/sum(len(b[-1]) for b in batches))
    result=dict(cut=cuts[np.argmin(losses)].item(),grid=cuts.tolist(),loss=losses)
    print(seed,result['cut'],min(losses),losses[-1],flush=True)
    return result
def execute(f,env,*args):
    src=inspect.getsource(f).replace('24200000','27100000').replace('24260000','27110000').replace("'AB'.index","'F'.index").replace('rung24_','rung27_').replace('25220000','27120000').replace('rung25_switch','rung27_switch')
    ns=dict(env,cls=agent,agent=agent);exec(src,ns)
    ns[f.__name__](*args)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='fit':(dst/'rung27_fit.json').write_text(json.dumps([fitwrite(i) for i in range(2)],indent=2))
        elif t=='scene':
            for f in [scenes24.collect,scenes24.test]:execute(f,vars(scenes24),'F')
        elif t.startswith('s'):execute(sw.evaluate,vars(sw),'F',int(t[1]),int(t[2]))
        else:execute(prev.life,vars(prev),'F',int(t[0]),int(t[1]))

