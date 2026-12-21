from scale20td_eval import *
def score(c,x):
    m=c.net
    ha=torch.cat([c.h[:,None].expand(-1,9,-1),c.eye.expand(len(x),-1,-1)],2)
    near=m.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
    unit=((m.far[0].bias+c.h@m.far[0].weight[:,:128].T)[:,:,None]+c.p).tanh()
    return near+(unit*m.far[2].weight[:,:,None]).sum(1)+m.far[2].bias
@torch.no_grad()
def trace():
    n=128
    net,g=get('t')
    w=room(n,211110,'color')
    c=Agent(net,n,g,'on')
    rows=[]
    def diff(x):return x.abs().flatten(1).mean(1)
    def weights(t):
        v=t*g[1].alpha
        return v*(.1/v.abs().sum(2,keepdim=True).clamp_min(.1))
    for t in range(384):
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        b=twin(c,'carry')
        alive=w.alive.clone()
        ix=torch.where(alive)[0]
        a=c.act(x)
        saved=c.slow
        delta=c.delta.clone()
        delta[ix]=delta[ix.roll(1)]
        # Same h, x and old trace. Swap only one write.
        h=b.h
        d,m=g[1].gate(delta[:,None]).unbind(1)
        other=torch.lerp(b.slow,c.h[:,:,None]*h[:,None,:]*m.tanh()[:,None,None],d.sigmoid()[:,None,None])
        dr,_,_=w.step(a)
        c.observe(a,alive,dr)
        if t%2==0:
            xx=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            l=twin(c,'carry');r=twin(c,'carry');r.slow=other
            la=l.act(xx);ra=r.act(xx)
            ll=score(l,xx);rr=score(r,xx)
            assert torch.equal(ll.argmax(1),la)
            top=ll.topk(2).values
            rows.append(torch.stack([w.alive,(delta-c.delta).abs(),diff(other-saved),diff(weights(other)-weights(saved)),diff(l.h-r.h),diff(ll-rr),top[:,0]-top[:,1],la!=ra,c.r.abs()],1).cpu())
    w.pool.shutdown()
    y=torch.cat(rows).numpy();z=y[y[:,0]>0]
    print(len(z),z.mean(0),z[:,7].sum(),flush=True)
    np.savez_compressed(dst/'path21_trace.npz',rows=y)
@torch.no_grad()
def context():
    net,g=get('t')
    results=[]
    for j in range(4):
        w=room(512,12002000+10*j,'color')
        c=Agent(net,512,g,'on')
        rows=[]
        play(w,c,96)
        for k in range(7):
            change(w,'color',12002100+10*j+k)
            dist=(w.box-w.pos[:,None]).norm(dim=2)
            d=dist.gather(1,w.role.argmin(1)[:,None])[:,0]
            q=torch.stack([w.alive,w.store,d,(w.role==0).sum(1)],1).cpu().numpy()
            y=summarize(play(w,c,96)[0])
            rows.append(np.column_stack([q,y]))
        w.pool.shutdown()
        results.append(np.stack(rows))
    a=np.concatenate(results,axis=1)
    old=np.load(dst/'scale20_t_color.npz')['rows'][:,0]
    assert np.array_equal(old,a[:,:,4:])
    print(a[:,a[-1,:,0]>0,:4].mean(1))
    np.savez_compressed(dst/'path21_context.npz',rows=a)
if __name__=='__main__':trace();context()
