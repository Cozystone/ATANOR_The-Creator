"""Decompose fresh task success into first contact and later attempts on the same trajectories."""
from world32_train import *

@torch.no_grad()
def events32(tag):
    n=512
    net,_,_,code=begin()
    if tag!='home':net.load_state_dict(torch.load(dst/f'world32_end{tag}.pt',weights_only=True,map_location=M.DEV))
    net.eval();c=Agent(net,n,code)
    w=Rooms(n,32923000)
    out=[]
    try:
        for t in range(384):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();dr,k,_=w.step(a)
            out.append(torch.stack([k>=0,dr>0,dr<-.015],1))
            c.observe(a,al,dr)
    finally:w.pool.shutdown()
    v=torch.stack(out,1).cpu().numpy()[np.arange(n)[:,None],w.cut[:,None]+np.arange(96)]
    hit,good,bad=v.transpose(2,0,1)
    hit&=w.cut[:,None]+np.arange(96)<w.cuts[:,1,None]
    k=hit.cumsum(1)
    first=(good&hit&(k==1)).any(1)
    try3=(good&hit&(k<=3)).any(1)
    assert np.array_equal(try3,np.load(dst/f'world32_eval{tag}.npz')['fresh'][:,6])
    attempted=hit.any(1)
    hurt=(bad&hit&(k==1)).any(1)
    a=np.column_stack([attempted,first,try3&~first,hurt,hurt&try3])
    np.savez_compressed(dst/f'world32_contact{tag}.npz',rows=a)
    print(tag,a.mean(0),flush=True)
if __name__=='__main__':
    todo=set(['home']+list(map(str,range(5))))
    while todo:
        for t in sorted(todo):
            f=dst/f'world32_eval{t}.npz'
            if f.exists() and time.time()-f.stat().st_mtime>3:
                if not (dst/f'world32_contact{t}.npz').exists():events32(t)
                todo.remove(t)
        if todo:time.sleep(15)
