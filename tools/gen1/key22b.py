"""B: counterbalanced replay of spontaneous successful hand contacts, not life scores."""
from key22 import *
from scale20td_eval import get as scale
from path21_recall import Recall
from syn19_stats import ci
@torch.no_grad()
def scenes(seed):
    n=256
    net,g=parent('home12')
    c=Real(net,n,g,'on');w=room(n,seed,'color')
    picked=torch.zeros_like(w.alive)
    rows=[]
    try:
        for t in range(384):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x);al=w.alive.clone()
            dr,k,_=w.step(a);c.observe(a,al,dr)
            use=(k>=0)&al&(~picked)&(x[:,481]>.15)&(x[:,481]<.69)
            rows.append(torch.cat([x[use],a[use,None]],1))
            picked|=use
        return torch.cat(rows),w.drain
    finally:w.pool.shutdown()
@torch.no_grad()
def test(data,drain,law,delay=16,reverse=False):
    x=data[:,:-1].clone();a=data[:,-1].long()
    assert len(a.unique())==1
    n=len(a)
    pic=x[:,:480].reshape(n,3,10,16)
    if law=='color':
        alt=pic.roll(1,1)
    else:
        pic=pic.mean(1,keepdim=True).expand(-1,3,-1,-1)
        alt=pic.flip(-1)
    views=torch.stack([pic,alt],1).reshape(n,2,480)
    store=x[:,481]
    idle=W.O.whole(store-drain)-W.O.whole(store)
    scores=[]
    for name in (['home','block','delete'] if 'audit' in sys.argv else ['perfect','none','home','erase','bare']):
        net,g=parent('home12')
        if name=='erase':net,g=scale('t')
        def agent():
            if name in ('erase','delete'):
                if name=='delete':gpair=(g,None)
                else:gpair=g
                b=Recall(net,n,(g,None) if name=='delete' else g,'on');b.donor='erase';b.rate=1.
                return b
            if name=='bare':return Bare(net,n,(None,'off'),None)
            return Real(net,n,g,'on')
        results=[]
        for flip in [0,1]:
            c=agent()
            history=[]
            for i in ([1,0] if reverse else [0,1]):
                cue=x.clone();cue[:,:480]=views[:,i]
                # Replay the recorded act and intrinsic consequences at a matched state.
                c.act(cue)
                dr=W.O.whole((store+(W.GAIN if i==flip else -W.HARM)-drain).clamp(0,1))-W.O.whole(store)
                c.observe(a,torch.ones_like(a,dtype=torch.bool),dr)
                history.append(dr)
                # Blank delay, no further outcome. No reset of internal traces.
                for j in range(delay):
                    blank=x.clone();blank[:,:480]=0
                    blank[:,480]=c.r;blank[:,482:491]=c.last
                    p=c.act(blank)
                    c.observe(p,torch.ones_like(a,dtype=torch.bool),idle)
            for q in [0,1]:
                probe=x.clone();probe[:,:480]=views[:,q]
                if name=='none':b=agent()
                else:
                    b=copy.copy(c)
                    for k,v in vars(c).items():
                        if torch.is_tensor(v):setattr(b,k,v.clone())
                if name=='block':b.val.zero_()
                touch=b.act(probe)==a
                if name=='perfect':
                    d=(views-probe[:,None,:480]).square().sum(-1)
                    touch=torch.stack(history,1).gather(1,d.argmin(1,keepdim=True))[:,0]>idle
                results.append((touch==(history[1-q if reverse else q]>idle)).float())
        scores.append(torch.stack(results,1))
    return torch.stack(scores,1).cpu().numpy()
if __name__=='__main__':
    samples=[]
    for j in range(4):
        data,drain=scenes((22610000 if 'audit' in sys.argv else 22600000)+j)
        print(j,len(data),flush=True)
        if 'audit' in sys.argv:
            samples.append(np.stack([test(data,drain,'color',d,r) for d in (0,16) for r in (False,True)],1))
        else:samples.append(np.stack([test(data,drain,l) for l in ['color','mirror']],1))
    z=np.concatenate(samples)
    np.savez_compressed(dst/('key22b_audit.npz' if 'audit' in sys.argv else 'key22b.npz'),rows=z)
    print(z.shape,z.mean((0,3)),flush=True)

