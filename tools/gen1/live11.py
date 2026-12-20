from pair10_joint import *
import resume601 as rs
from joint4 import life as native
from due_order import events
runroot=cache/'live11'
runroot.mkdir(exist_ok=True)
def restore():
    net,opt,rng=rs.load(dst/'resume601_origin.pt')
    g=model(net,dst/'vital5_long.pt')
    assert all(int(opt.state[p]['step'])==300 for p in net.cell.parameters())
    for group in opt.param_groups:group['lr']=.00002
    return net,opt,rng,g

@torch.no_grad()
def sample(net,g,k):
    seed=10100000+k
    w=room(64,seed,'color')
    c=Real(net,64,g,'on')
    history=[]
    def beat(w,c,record):
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        a=c.act(x)
        al=w.alive.clone()
        if record:history.append([x,a,al,c.p])
        dr,hit,_=w.step(a)
        c.observe(a,al,dr)
        if record:history[-1].append(dr)
        return hit,a
    try:
        cut=64+(31*k)%65
        for _ in range(cut):
            beat(w,c,True);w.store.clamp_min_(.5)
        change(w,'color',seed+500)
        w.store.fill_(.5)
        other=fork(w);b=twin(c,'block')
        seen=torch.zeros_like(w.alive)
        mismatch=0;post=0;score=[]
        for _ in range(96):
            hit,a=beat(w,c,True)
            h,z=beat(other,b,False)
            mismatch=mismatch+((~seen)&((a!=z)|(hit!=h))).sum()
            post=post+(seen&(a!=z)).sum()
            seen|=hit>=0
            score.append(torch.stack([W.O.whole(q.store) for q in (w,other)]))
        assert mismatch.item()==0
        log=dict(seed=seed,cut=cut,contact=int(seen.sum()),changed=int(post),
                 mean=torch.stack(score).mean((0,2)).tolist(),alive=[int(q.alive.sum()) for q in (w,other)])
        return [torch.stack(v) for v in zip(*history)],log
    finally:w.pool.shutdown()

def update(net,opt,data):
    x,a,al,p,dr=data
    h=x.new_zeros(x.size(1),128)
    states=[]
    for xt in x:
        h=net.cell(xt,h)
        states.append(h)
    h=torch.stack(states)
    ar=torch.arange(x.size(1),device=M.DEV)
    col=p.gather(3,a[:,:,None,None].expand(-1,-1,64,1)).squeeze(3)
    z=F.linear(h,net.far[0].weight[:,:128],net.far[0].bias)+col
    pred=net.far[2](z.tanh()).squeeze(-1)
    target=torch.zeros_like(dr)
    for t in reversed(range(len(dr)-1)):
        target[t]=M.R.FADE*al[t+1]*(dr[t+1]+target[t+1])
    loss=((pred-target).square()*al).sum()/al.sum()
    opt.zero_grad();loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    return float(loss.detach())

def train():
    rs.verify()
    net,opt,rng,g=restore()
    ref=net.cell.weight_hh.detach().clone()
    log=[];mon={};selected=0
    for k in range(25):
        if k:
            data,row=sample(net,g,k)
            row['loss']=update(net,opt,data)
            row['gru_norm']=float((net.cell.weight_hh-ref).detach().norm())
            log.append(row)
            print(k,row,flush=True)
        if k%8==0:
            l,y=native(net,g,'on',10101200,128,384,None,None,True)
            r=events(l)[3]
            mon[k]=[float(y.mean()),float(r.any(1).mean())]
            print('monitor',k,mon[k],flush=True)
            rs.save(runroot/f'{k}.pt',600+k,net,opt,rng)
            if mon[k][0]<mon[0][0]-.08:break
            selected=k
    assert selected
    path=dst/'live11.pt'
    torch.save(rs.load(runroot/f'{selected}.pt')[0].state_dict(),path)
    cfg=dict(selected=selected,monitor=mon,log=log,code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    for f in [path,dst/'vital5_long.pt',dst/'resume601_origin.pt']:
        cfg[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    cfg['id']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    (dst/'live11.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':train()
