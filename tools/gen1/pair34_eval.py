"""Evaluate actual movement, opportunities, successful contacts, and competing deaths."""
from pair34 import *
import world32_eval as ev
N=512

def agent(tag):
    net,_,_,code=begin()
    if tag!='home':
        p=dst/(f'world32_end{tag[1]}.pt' if tag[0]=='A' else f'pair34_end{tag}.pt')
        mismatch=net.load_state_dict(torch.load(p,weights_only=True,map_location=M.DEV),strict=False)
        assert not mismatch.unexpected_keys and mismatch.missing_keys==([] if tag[0]=='A' else ['mem32.weight'])
    net.eval()
    def make(n,swap=False):
        c=Agent(net,n,code)
        if swap:
            step=c.input32.step
            c.input32.step=lambda x:step(x).roll(1,0)
        return c
    return make

@torch.no_grad()
def probes(tag,make,mode):
    w=Rooms(N,32923000)
    if tag in ('oracle','learn'):c=ref(w,tag)
    else:c=make(N,mode=='swap')
    data=[]
    try:
        for t in range(384):
            if mode=='reset':c.h[torch.as_tensor((w.cuts==t).any(1),device=M.DEV)]=0
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone()
            _,db,dp=w._rays(w.pos,w.yaw[:,None])
            dist=db[:,:,0].amin(1)
            can=(t>=w.dark)&al&(dist<=W.REACH)&(dist<dp[:,0])
            pos=w.pos;yaw=w.yaw
            dr,k,died=w.step(a)
            c.observe(a,al,dr)
            assert torch.equal(can&(a==4),k>=0)
            data.append(torch.stack([al,can,k>=0,dr>0,died,(w.pos-pos).norm(dim=1),(w.yaw-yaw).abs(),a==1,(a==2)|(a==3),a==4],1))
    finally:w.pool.shutdown()
    v=torch.stack(data,1).cpu().numpy()[np.arange(N)[:,None],w.cut[:,None]+np.arange(96)]
    v*=((w.cut[:,None]+np.arange(96))<w.cuts[:,1,None])[:,:,None]
    al,can,hit,good,dead,move,turn,fwd,rot,hand=v.transpose(2,0,1)
    cnt=hit.cumsum(1)
    first=((good>0)&(cnt==1)).any(1)
    three=((good>0)&(cnt<=3)).any(1)
    no=~hit.any(1);chance=can.any(1)
    wait=np.where(good>0,np.arange(96),96).min(1)
    r=np.column_stack([first,three&~first,three,wait,al[:,0],chance,~no,no&dead.any(1),~al[:,0].astype(bool),no&chance,al.sum(1),move.sum(1),turn.sum(1),fwd.sum(1),rot.sum(1),can.sum(1),hit.sum(1),w.alive.cpu().numpy(),w.law])
    if mode=='own' and (tag=='home' or tag.startswith('A')):
        old=np.load(dst/f"world32_contact{tag if tag=='home' else tag[1]}.npz")['rows']
        assert np.array_equal(old[:,:3],r[:,[6,0,1]])
    print(tag,mode,r[:,:10].mean(0),flush=True)
    return r

@torch.no_grad()
def seven(make,law,swap=False):
    seed=32921000+int(law=='order')*500
    w=room(N,seed,law);c=make(N,swap)
    try:
        sw.play(w,c,96)
        seq=[]
        for j in range(7):
            sw.change(w,law,seed+1000+j)
            y,_=sw.play(w,c,96)
            seq.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1))
        return torch.stack(seq,1).cpu().numpy()
    finally:w.pool.shutdown()

@torch.no_grad()
def run(tag,phase):
    f=dst/f'pair34_{phase}{tag}.npz'
    if f.exists():return
    make=agent(tag) if tag not in ('learn','oracle') else None
    out={}
    if phase=='probe':
        out['own']=probes(tag,make,'own')
        if make:
            out['reset']=probes(tag,make,'reset')
            if tag.startswith('A'):out['swap']=probes(tag,make,'swap')
    else:
        if tag.startswith('A') or tag=='home':
            old=np.load(dst/f"world32_eval{tag if tag=='home' else tag[1]}.npz")
            out.update({k:old[k] for k in ('seq','general','time','same','timeswap')})
            if tag.startswith('A'):out['donor']=seven(make,'color',True)
        else:
            out['seq']=seven(make,'color')
            for law in ['color','same','time']:out[law]=ev.scene(make,law)
            a=make(1)
            A=lambda net,n,g,on:make(n)
            log,y=factory(prev.native.__wrapped__,Core=A)(a.net,a.genes,'on',32924000,N,384,None,None,True)
            i,_,_,h=prev.events(log)
            out['general']=np.column_stack([y,np.bincount(i,h.any(1),minlength=N),np.bincount(i,minlength=N)])
        out['order']=seven(make,'order')
        w=W.World(N,34101000)
        try:
            sw.play(w,make(N),1152)
            out['long']=w.alive.cpu().numpy()
        finally:w.pool.shutdown()
    np.savez_compressed(f,**out)
    print(tag,phase,'done',flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    todo=sys.argv[2:]
    while todo:
        for t in todo.copy():
            if t[0] in 'BC':
                f=dst/f'pair34_end{t}.pt'
                if not f.exists() or time.time()-f.stat().st_mtime<3:continue
            run(t,phase);todo.remove(t)
        if todo:time.sleep(20)

