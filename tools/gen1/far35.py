"""Paired four schedules, no changes to the original learner or models."""
from pair34_eval import *
import copy
store35=cache/'far35'
store35.mkdir(exist_ok=True)

def learn(net,opt,gen,code,seed,tag,slow):
    net.train()
    batch,log=collect(net,gen,code,Rooms(128,seed))
    it=iter(log)
    hook=plug(net,lambda x:next(it))
    try:
        if slow is None:
            M.grow_step(net,opt,batch,farsteps=int(tag[0]))
        else:
            assert net.fo==0
            slow_step(net,opt,batch,slow)
            with torch.no_grad():
                for p,v in zip(slow.parameters(),net.far.parameters()):p.lerp_(v,.01)
    finally:hook.remove()
    assert next(it,None) is None

@torch.no_grad()
def check35(net,code):
    net.eval()
    w=W.World(512,35000000)
    try:
        c=Agent(net,512,code)
        hs=[]
        for t in range(384):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();dr,_,_=w.step(a);c.observe(a,al,dr)
            hs.append(c.h[al])
        v=torch.cat(hs)
        eig=torch.linalg.eigvalsh(torch.cov(v.T.double()))
        q=dict(survive=w.alive.float().mean().item(),dead=(v.std(0)<.001).float().mean().item(),sat=((v.abs()>=.99).float().mean(0)>=.95).float().mean().item(),dim=float(eig.sum().square()/eig.square().sum()))
    finally:w.pool.shutdown()
    del w,v,hs,c
    z=probes('new',lambda n,swap:Agent(net,n,code),'curve')
    q.update(first=z[:,0].mean(),later=z[:,1].mean(),three=z[:,2].mean(),travel=z[:,11].sum()/z[:,10].sum())
    return q

def main35(tag):
    net,opt,gen,code=begin()
    s=int(tag[1])
    slow=copy.deepcopy(net.far).requires_grad_(False) if tag[0]=='T' else None
    file=store35/f'{tag}.pt'
    path=dst/f'far35_run{tag}.json'
    hist=[]
    if file.exists():
        d=torch.load(file,map_location='cpu',weights_only=True)
        hist=d['history']
        net.load_state_dict(d['model']);opt.load_state_dict(d['adam']);net.opt_far.load_state_dict(d['far'])
        gen.set_state(d['generator'])
        if slow is not None:slow.load_state_dict(d['slow'])
    # Exact replay of A is archived every 10 updates. Restore Adam only at its last step.
    saved=0
    if tag[0]=='8':
        prior=torch.load(folder/f'A{s}.pt',map_location='cpu',weights_only=True)
        saved=prior['u']
    for k in range(hist[-1]['step']+1 if hist else 0,301):
        if hist and hist[-1]['stop']:break
        if k and k<=saved:
            if k%10:continue
            net.load_state_dict(torch.load(folder/f'A{s}_{k}.pt',map_location=M.DEV,weights_only=True))
            if k==saved:
                assert all(torch.equal(v.cpu(),prior['model'][n]) for n,v in net.state_dict().items())
                opt.load_state_dict(prior['adam']);net.opt_far.load_state_dict(prior['far'])
                gen.set_state(prior['generator'])
        elif k:learn(net,opt,gen,code,32100000+1000*s+k,tag,slow)
        if k%10:continue
        q=check35(net,code)
        if not k:assert q['survive']==np.load(dst/'far35_H_0.npy').mean()
        q.update(step=k,stop=bool(k and q['survive']<hist[0]['survive']-.08))
        hist.append({j:(float(v) if isinstance(v,np.floating) else v) for j,v in q.items()})
        print(tag,k,q,flush=True)
        torch.save(dict(history=hist,model=net.state_dict(),adam=opt.state_dict(),far=net.opt_far.state_dict(),generator=gen.get_state(),slow=slow.state_dict() if slow is not None else None),file.with_suffix('.tmp'))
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
        w=W.World(N,34101000)
        try:
            sw.play(w,make(N),1152);out['long']=w.alive.cpu().numpy()
        finally:w.pool.shutdown()
        np.savez_compressed(dst/f'far35_eval{tag}.npz',**out)
# Snapshot of move_in.grow_step except the target. Keep the original module globals.
from move_in import R, K5, LAST, BODY, A9, nn
def slow_step(net,opt,lives,slow,farsteps=8):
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
        tail=slow(H)[...,0];tail[-1]=0
        ahead[:-1]=R.FADE*al[1:]*(rs[1:]+tail[1:])
    far = lambda Hc: (((net.judge(Hc, X, learn=True) - ahead) ** 2) * al).sum() / al.sum().clamp(min=1)
    if net.phb > 0:
        lf = far(H.detach()); loss = loss + lf; out["far"] = float(lf.detach())
        with torch.no_grad():
            net.msq2.mul_(.99).add_(.01 * lf.detach())
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    if net.phb > 0:
        Hd = H.detach()
        for _ in range(farsteps):
            lf2 = far(Hd); net.opt_far.zero_grad(); lf2.backward(); net.opt_far.step()
    return out
if __name__=="__main__":
    for tag in sys.argv[1:]:main35(tag)

