"""The four slot contents enter only the GRU input. No change to grow_step."""
from world32 import *
import resume601 as rs
import time
folder32=cache/'world32'
folder32.mkdir(exist_ok=True)

def begin():
    rs.verify()
    net,opt,gen=rs.load(cache/'home12/300.pt')
    frozen,g=parent('home12')
    assert all(torch.equal(v,frozen.state_dict()[k]) for k,v in net.state_dict().items())
    assert int(opt.state[net.cell.weight_hh]['step'])==600
    net.mem32=torch.nn.Linear(256,497,bias=False,device=M.DEV)
    torch.nn.init.zeros_(net.mem32.weight)
    opt.add_param_group({'params':net.mem32.parameters()})
    code=Slots(frozen,1,g)
    return net,opt,gen,code

class Input:
    def __init__(s,n,code):
        s.bank=Auto(n,code.slow,0);s.bank.literal=True
        s.centre=code.centre.detach()
        s.q=None
    @torch.no_grad()
    def step(s,x):
        if s.q is not None:s.bank.write(s.q,None,x[:,480])
        s.q=F.linear(x[:,:480].reshape(-1,3,10,16)[:,:,:,7:9].flatten(1),s.centre).tanh()
        return s.bank.values.flatten(1)

def plug(net,fn):
    def add(_,args):
        x,h=args
        return x+net.mem32(fn(x)),h
    return net.cell.register_forward_pre_hook(add)

def collect(net,gen,code,w):
    z=Input(w.n,code);log=[]
    def read(x):
        log.append(z.step(x))
        return log[-1]
    hook=plug(net,read)
    try:batch=M.live(net,w,gen,sample=0.)
    finally:hook.remove();w.pool.shutdown()
    return batch,log

def update(net,opt,gen,code,seed):
    net.train()
    batch,log=collect(net,gen,code,Rooms(128,seed))
    it=iter(log);hook=plug(net,lambda x:next(it))
    try:loss=M.grow_step(net,opt,batch)
    finally:hook.remove()
    assert next(it,None) is None and torch.isfinite(net.mem32.weight).all()
    return loss

class Agent(Real):
    def __init__(s,net,n,code):
        super().__init__(net,n,code.genes,'on')
        s.input32=Input(n,code)
    def act(s,x):
        hook=plug(s.net,s.input32.step)
        try:return super().act(x)
        finally:hook.remove()

@torch.no_grad()
def check(net,code,initial=False):
    net.eval()
    w=W.World(128,32004000)
    c=Agent(net,128,code)
    if initial:base=Real(code.net,128,code.genes,'on')
    hist=[];occupied=0
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x)
            if initial:
                assert torch.equal(a,base.act(x)) and torch.equal(c.h,base.h)
                occupied+=int(c.input32.bank.values.any((1,2,3)).sum())
            al=w.alive.clone();dr,_,_=w.step(a)
            hist.append(c.h[al])
            c.observe(a,al,dr)
            if initial:base.observe(a,al,dr)
    finally:w.pool.shutdown()
    v=torch.cat(hist)
    if initial:assert occupied>0
    return dict(survive=w.alive.float().mean().item(),dead=(v.std(0)<.001).float().mean().item(),sat=((v.abs()>=.99).float().mean(0)>=.95).float().mean().item(),norm=net.mem32.weight.norm().item(),occupied=occupied if initial else None)

def pre():
    net,opt,gen,code=begin()
    q=check(net,code,True)
    batch,log=collect(net,gen,code,Rooms(128,32005000))
    h=torch.zeros(128,128,device=M.DEV);states=[]
    for x,m in zip(batch['X'][:-1],log):
        h=net.cell(x+net.mem32(m),h);states.append(h)
    a=F.one_hot(batch['A'][-2],9).float()
    ha=torch.cat([h,a],1)
    x=batch['X'][-2];mask=batch['AL'][-2].float()
    loss=((net.fore(ha,x)[:,480]-batch['X'][-1,:,480]).square()*mask).sum()
    gs=torch.autograd.grad(loss,states+[net.mem32.weight])
    q['sensor_grad']=float(gs[-1].norm())
    q['lag_norm']={str(k):float(gs[-2-k].norm()/gs[-2].norm()) for k in (0,32,64,96,192,382)}
    q['far_to_cell']=torch.autograd.grad(net.judge(ha.detach(),x,learn=True).sum(),net.cell.weight_hh,allow_unused=True)[0] is not None
    print(q,flush=True)
    (dst/'world32_pre.json').write_text(json.dumps(q))
def fit(s):
    assert (dst/'world32_pre.json').exists()
    def refrow(tag):
        a=np.load(dst/f'world32_{tag}.npz')['rows']
        return np.array([a[:,3].mean(),(a[:,5]<96).mean()])
    assert min(refrow('oracle')-refrow('home'))>.1
    refrow('learn')
    net,opt,gen,code=begin()
    f=folder32/f'{s}.pt';report=dst/f'world32_train{s}.json'
    hist=[];start=0
    if f.exists():
        d=torch.load(f,weights_only=True,map_location='cpu')
        net.load_state_dict(d['model']);opt.load_state_dict(d['adam']);net.opt_far.load_state_dict(d['far'])
        gen.set_state(d['generator']);start=d['u']+1
        hist=[v for v in json.loads(report.read_text()) if v['step']<start]
        if hist[-1]['stop']:return
    now=time.monotonic()
    for k in range(start,301):
        if k:
            loss=update(net,opt,gen,code,32100000+1000*s+k)
            if k==1 or k%5==0:print(s,k,round(time.monotonic()-now,1),loss['far'],flush=True)
        if k%10==0:
            q=check(net,code)
            q.update(step=k,stop=bool(hist and q['survive']<hist[0]['survive']-.08))
            print(s,q,flush=True);hist.append(q)
            report.write_text(json.dumps(hist,indent=2))
            rs.save(f.with_suffix('.tmp'),k,net,opt,gen)
            f.with_suffix('.tmp').replace(f)
            if q['stop'] or k==300:
                torch.save(net.state_dict(),dst/f'world32_end{s}.pt')
                return
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='pre':pre()
        else:fit(int(arg))

