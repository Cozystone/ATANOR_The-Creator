from rear2 import birth, M, World, torch, np, dst, hashlib, json, sys
from joint4 import Native, model

@torch.no_grad()
def phase(c,seed,length,practice=False,block=False):
    w=World(len(c.h),seed)
    log=[]
    try:
        for t in range(length):
            x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
            a=c.act(x)
            alive=w.alive.clone()
            dr,hit,_=w.step(a)
            if practice:
                assert w.alive.all()
                w.store.clamp_min_(.5)
            if block:
                old=c.keys,c.val,c.age
            c.observe(a,alive,dr)
            if block:
                c.keys,c.val,c.age=old
                c.age=c.age+1
            log.append(w.meals.clone())
        m=torch.stack(log,1)
        def when(k):
            return length-(m>=k).sum(1)
        first,second=when(1),when(2)
        return torch.stack([first,second,(m[:,-1]>=2),w.alive,m[:,-1]],1).cpu().numpy()
    finally:
        w.pool.shutdown()

def run(k,block):
    net=birth()
    path=dst/'vital5_long.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='153e4fe885cc2ebfe37ae8fcaf944da1e55be5713725f697525c9ed74b8a2762'
    genes=model(net,path)
    c=Native(net,512,genes,'on')
    out=[]
    for j in range(5):
        if j in (0,1,4):
            replica=Native(net,512,genes,'on')
            for name,v in vars(c).items():
                if torch.is_tensor(v):setattr(replica,name,v.clone())
            y=phase(replica,9994100+k,384,block=block)
            print(k,block,j,y.mean(0),flush=True)
            out.append(y)
        if j<4:phase(c,9994200+10*k+j,96,True)
    np.savez_compressed(dst/f'age8_{k}_{int(block)}.npz',rows=out)

if __name__=='__main__':run(int(sys.argv[1]),bool(int(sys.argv[2])))
