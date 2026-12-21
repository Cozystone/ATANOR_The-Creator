"""Fixed evaluation seeds excluded from training. Evaluate all terminal snapshots."""
from world32_train import *
import copy
N=512
@torch.no_grad()
def scene(make,law,swap=False):
    x,d=torch.load(cache/f"world32_{'place' if law in ('place','same') else 'color'}.pt",weights_only=True,map_location=M.DEV)
    if law=='color':
        x[:,1]=x[:,0].clone()
        x[:,1,:480]=x[:,0,:480].reshape(-1,3,160).roll(1,1).flatten(1)
    if law=='same':x[:,1]=x[:,0].clone()
    if law=='time':x[:,0,481]=.45
    out=[]
    for flip in range(3 if law=='time' else 2):
        c=make(N)
        if swap:
            step=c.input32.step
            c.input32.step=lambda x:step(x).roll(1,0)
        al=torch.ones(N,device=M.DEV,dtype=torch.bool)
        def probe(z,y):
            p=copy.copy(c)
            for k,v in vars(c).items():
                if torch.is_tensor(v):setattr(p,k,v.clone())
            # Save state around the GRU input hook, including the donor version.
            q=c.input32.q
            bank=c.input32.bank
            saved=bank.keys,bank.values.clone(),bank.valid.clone()
            out.append((p.act(z)==4)==bool(y))
            bank.keys,bank.values,bank.valid=saved
            c.input32.q=q
        for beat in range(48 if law=='time' else 34):
            if law=='time':
                j=((beat+1)//12+flip)%3
                if beat in (25,36,47) and j!=1:probe(x[:,0],j==0)
                cue=beat in (0,12,24)
                delta=[W.GAIN,0.,-W.HARM][j]
                z=x[:,0].clone()
            else:
                j=beat//17;cue=beat%17==0
                delta=W.GAIN if j==flip else -W.HARM
                z=x[:,j].clone()
            if not cue:
                z[:,:480]=0;z[:,480]=c.r;z[:,482:491]=c.last
            a=c.act(z)
            if cue:a.fill_(4)
            store=z[:,481]
            dr=W.O.whole((store+(delta if cue else 0.)-d).clamp(0,1))-W.O.whole(store)
            c.observe(a,al,dr)
        if law!='time':
            for j in range(2):probe(x[:,j],j==flip)
    return torch.stack(out,1).float().mean(1).cpu().numpy()

@torch.no_grad()
def test(tag):
    net,_,_,code=begin()
    if tag!='home':net.load_state_dict(torch.load(dst/f'world32_end{tag}.pt',weights_only=True,map_location=M.DEV))
    net.eval()
    make=lambda n:Agent(net,n,code)
    results={}
    for law in ['color','place','same','time']:
        results[law]=scene(make,law)
        results[law+'swap']=scene(make,law,True)
    print(tag,'scene',[(k,v.mean()) for k,v in results.items()],flush=True)
    w=W.World(N,32921000);c=make(N)
    try:
        sw.play(w,c,96)
        seq=[]
        for j in range(7):
            sw.change(w,'color',32922000+j)
            y,_=sw.play(w,c,96)
            seq.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1))
        results['seq']=torch.stack(seq,1).cpu().numpy()
    finally:w.pool.shutdown()
    results['fresh']=measure(tag,32923000,N,make(N))
    A=lambda net,n,g,on:make(n)
    log,y=factory(prev.native.__wrapped__,Core=A)(net,code.genes,'on',32924000,N,384,None,None,True)
    i,_,_,h=prev.events(log)
    results['general']=np.column_stack([y,np.bincount(i,h.any(1),minlength=N),np.bincount(i,minlength=N)])
    w=W.World(N,32925000);c=make(N)
    try:
        sw.play(w,c,96);sw.change(w,'color',32925100)
        y,_=sw.play(w,c,288)
        results['first']=y[:,:,4].amax(1).cpu().numpy()
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'world32_eval{tag}.npz',**results)
    print(tag,'done',flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='queue':
            pending=set(map(str,range(5)))
            while pending:
                for s in sorted(pending):
                    p=dst/f'world32_end{s}.pt'
                    if p.exists() and time.time()-p.stat().st_mtime>3:
                        if not (dst/f'world32_eval{s}.npz').exists():test(s)
                        pending.remove(s)
                if pending:time.sleep(15)
        else:test(tag)
