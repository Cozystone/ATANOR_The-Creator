"""flow36: scale only the path from the lived far loss into H before joint clipping."""
from pair34_eval import *
from move_in import R,K5,LAST,BODY,A9,nn
store=cache/'flow36'
store.mkdir(exist_ok=True)

def route(h,g):
    return h.detach()+g*(h-h.detach())

def verify36():
    net,opt,gen,code=begin()
    batch,log=collect(net,gen,code,Rooms(128,32100001))
    X,A=batch['X'],batch['A']
    h=X.new_zeros(128,128)
    states=[]
    for x,a,z in zip(X,A,log):
        h=net.cell(x+net.mem32(z),h)
        states.append(torch.cat([h,F.one_hot(a,9).float()],1))
    H=torch.stack(states)
    def grad(g):
        y=net.judge(route(H,g),X,learn=True)
        return torch.autograd.grad(y.square().mean(),[H,net.cell.weight_hh,*net.far.parameters()],retain_graph=True)
    full=grad(1);weak=grad(.1);off=grad(0)
    for j,(a,b,c) in enumerate(zip(full,weak,off)):
        assert a.norm()>0
        if j<2:
            assert not c.any() and (b-.1*a).norm()/a.norm()<1e-5
        else:assert torch.equal(a,b) and torch.equal(a,c)
        print(j,float(a.norm()),float(b.norm()),float(c.norm()))

def learn36(net,opt,gen,code,seed,arm):
    net.train()
    if arm=='N':
        w=Rooms(128,seed)
        try:batch=M.live(net,w,gen,sample=0.)
        finally:w.pool.shutdown()
        M.grow_step(net,opt,batch,farsteps=0)
        assert not net.mem32.weight.any()
        return
    batch,log=collect(net,gen,code,Rooms(128,seed))
    it=iter(log)
    hook=plug(net,lambda x:next(it))
    try:step36(net,opt,batch,{'W':.1,'F':1}[arm])
    finally:hook.remove()
    assert next(it,None) is None

def magnitude(c):
    f=c.net.far
    unit=((f[0].bias+c.h@f[0].weight[:,:128].T)[:,:,None]+c.p).tanh()
    return ((unit*f[2].weight[:,:,None]).sum(1)+f[2].bias).square().mean(1)

@torch.no_grad()
def long36(net,code):
    w=W.World(512,34101000)
    c=Agent(net,512,code);rows=[]
    try:
        for t in range(1152):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();pos=w.pos
            dr,k,_=w.step(a);c.observe(a,al,dr)
            rows.append(torch.stack([w.alive,al,(w.pos-pos).norm(dim=1)*al,(dr>0)&al,(k>=0)&al,(dr<0)&(k>=0)&al,w.store*al],1))
        return torch.stack(rows,1).reshape(512,6,192,7).sum(2).cpu().numpy(),w.alive.cpu().numpy(),torch.stack(rows,1)[:,191::192,0].cpu().numpy()
    finally:w.pool.shutdown()

def old36(tag):
    net,_,_,code=begin()
    if tag!='home':net.load_state_dict(torch.load(cache/'far35'/f'{tag}.pt',map_location='cpu',weights_only=True)['model'])
    net.eval()
    blocks,end,alive=long36(net,code)
    src='pair34_e25home' if tag=='home' else 'far35_eval'+tag
    assert np.array_equal(end,np.load(dst/(src+'.npz'))['long'])
    np.savez_compressed(dst/f'flow36_long{tag}.npz',blocks=blocks,alive=alive)

# Original grow_step with only the far-to-state path varied and extra passes disabled.
def step36(net,opt,lives,g,farsteps=0):
    X, A, rs, al = lives["X"], lives["A"], lives["F"], lives["AL"].float(); T, n = A.shape
    h = torch.zeros(n, net.hid, device=X.device); hs = []
    for t in range(T):
        h = net.cell(X[t], h); hs.append(torch.cat([h, F.one_hot(A[t], A9).float() * al[t][:, None]], 1))
    H = torch.stack(hs); P = net.fore(H[:-1], X[:-1]); tg = X[1:]; mk = al[:-1]; mm = lambda z: (z * mk).sum() / mk.sum().clamp(min=1)
    with torch.no_grad():                                                              # running mean / mean square of every channel, over the beats it lived
        w_ = mk[..., None] / mk.sum().clamp(min=1); b1, b2 = (tg * w_).sum((0, 1)), ((tg ** 2) * w_).sum((0, 1))
        if net.seen == 0:
            net.m1.copy_(b1); net.m2.copy_(b2); net.seen.fill_(1.)
        else:
            net.m1.mul_(.99).add_(.01 * b1); net.m2.mul_(.99).add_(.01 * b2)
        raw = (P - tg) ** 2; net.msq.mul_(.99).add_(.01 * mm(raw[..., R.FELT]))
    e = ((P - tg) ** 2) / net.var()
    per = (e[..., :R.NPIC].sum(-1) + e[..., LAST].sum(-1)) / (R.NPIC + A9) + e[..., R.FELT:R.STORE + 1].mean(-1) + e[..., BODY].mean(-1)   # three streams: outside, its insides (felt, store - weighted as before entry), its new body senses (12-16: folding the 6 new senses into the insides stream would have cut felt's weight 4x)
    loss = mm(per)
    if K5 and hasattr(net, "pre5") and T > K5 + 1:                                   # the same two-stream miss, K5 beats ahead
        P5 = net.pre5(H[:-K5]); e5 = ((P5 - X[K5:]) ** 2) / net.var(); mk5 = al[:-K5] * al[K5:]
        per5 = (e5[..., :R.NPIC].sum(-1) + e5[..., LAST].sum(-1)) / (R.NPIC + A9) + e5[..., R.FELT:R.STORE + 1].mean(-1) + e5[..., BODY].mean(-1)
        loss = loss + (per5 * mk5).sum() / mk5.sum().clamp(min=1)
    out = dict(foretell=float(loss.detach()), pic_mse=float(mm(raw[..., :R.NPIC].mean(-1))), felt_mse=float(mm(raw[..., R.FELT])), body_mse=float(mm(raw[..., BODY].mean(-1))))
    with torch.no_grad():                                                              # lam_target with LAM = 1: what was really felt beyond the next beat, faded; nothing beyond death
        ahead = torch.zeros_like(rs)
        for t in reversed(range(T - 1)):
            ahead[t] = R.FADE * al[t + 1] * (rs[t + 1] + ahead[t + 1])
    far = lambda Hc: (((net.judge(Hc, X, learn=True) - ahead) ** 2) * al).sum() / al.sum().clamp(min=1)
    if net.phb > 0:
        lf = far(route(H,g)); loss = loss + lf; out["far"] = float(lf.detach())
        with torch.no_grad():
            net.msq2.mul_(.99).add_(.01 * lf.detach())
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    if net.phb > 0:
        Hd = H.detach()
        for _ in range(farsteps):
            lf2 = far(Hd); net.opt_far.zero_grad(); lf2.backward(); net.opt_far.step()
    return out
@torch.no_grad()
def check36(net,code):
    net.eval()
    w=W.World(512,35000000)
    try:
        c=Agent(net,512,code)
        hs=[];powers=[]
        for t in range(384):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();dr,_,_=w.step(a);c.observe(a,al,dr)
            hs.append(c.h[al]);powers.append(magnitude(c)[al])
        v=torch.cat(hs)
        eig=torch.linalg.eigvalsh(torch.cov(v.T.double()))
        q=dict(survive=w.alive.float().mean().item(),dead=(v.std(0)<.001).float().mean().item(),sat=((v.abs()>=.99).float().mean(0)>=.95).float().mean().item(),dim=float(eig.sum().square()/eig.square().sum()))
        q['far_rms']=float(torch.cat(powers).mean().sqrt())
        diff=w.alive.cpu().numpy().astype(int)-np.load(dst/'far35_H_0.npy')
        lo,hi=np.percentile(np.random.default_rng(3611).choice(diff,(4096,512)).mean(1),[2.5,97.5])
        q.update(lo=lo,hi=hi,stop=bool(hi<-.08),alarm=bool(diff.mean()<-.08))
    finally:w.pool.shutdown()
    del w,v,hs,c
    z=probes('new',lambda n,swap:Agent(net,n,code),'curve')
    q.update(again=(z[:,3]<96).mean(),first=z[:,0].mean(),later=z[:,1].mean(),three=z[:,2].mean(),travel=z[:,11].sum()/z[:,10].sum())
    return q

def main36(tag):
    net,opt,gen,code=begin()
    s=int(tag[1])
    file=store/f'{tag}.pt'
    path=dst/f'flow36_run{tag}.json'
    hist=[]
    if file.exists():
        d=torch.load(file,map_location='cpu',weights_only=True)
        hist=d['history']
        net.load_state_dict(d['model']);opt.load_state_dict(d['adam']);net.opt_far.load_state_dict(d['far'])
        gen.set_state(d['generator'])
    for k in range(hist[-1]['step']+1 if hist else 0,301):
        if hist and hist[-1]['stop']:break
        if k:learn36(net,opt,gen,code,32100000+1000*s+k,tag[0])
        if k%10:continue
        q=check36(net,code)
        if not k:assert q['survive']==np.load(dst/'far35_H_0.npy').mean()
        q.update(step=k)
        hist.append({j:(float(v) if isinstance(v,np.floating) else v) for j,v in q.items()})
        print(tag,k,q,flush=True)
        torch.save(dict(history=hist,model=net.state_dict(),adam=opt.state_dict(),far=net.opt_far.state_dict(),generator=gen.get_state()),file.with_suffix('.tmp'))
        file.with_suffix('.tmp').replace(file)
        path.write_text(json.dumps(hist))
    net.eval()
    def make(n,swap=False):
        c=Agent(net,n,code)
        if swap:
            step=c.input32.step
            c.input32.step=lambda x:step(x).roll(1,0)
        return c
    with torch.no_grad():
        out={}
        for mode in ('own','reset','swap'):out[mode]=probes(tag,make,mode)
        for law in ('color','same','time'):
            out[law]=ev.scene(make,law)
            out[law+'swap']=ev.scene(make,law,True)
        out.update(seq=seven(make,'color'),donor=seven(make,'color',True),order=seven(make,'order'))
        a=make(1)
        log,y=factory(prev.native.__wrapped__,Core=lambda net,n,g,on:make(n))(net,a.genes,'on',32924000,N,384,None,None,True)
        i,_,_,h=prev.events(log)
        out['general']=np.column_stack([y,np.bincount(i,h.any(1),minlength=N),np.bincount(i,minlength=N)])

        out['blocks'],out['long'],out['alive']=long36(net,code)
        np.savez_compressed(dst/f'flow36_eval{tag}.npz',**out)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='verify':verify36()
        elif t=='home' or t.startswith('0'):old36(t)
        else:main36(t)
