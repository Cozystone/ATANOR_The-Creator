from age8 import *
from rear2 import World
from joint4 import anchor
@torch.no_grad()
def replay(k):
    net=birth()
    genes=model(net,dst/'vital5_long.pt')
    def new():return Native(net,512,genes,'on')
    seed=9994100+k
    w=World(512,seed)
    c=new()
    done=torch.zeros_like(w.alive)
    key=c.keys[:,0].clone()
    reward=c.r.clone()
    for t in range(384):
        a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
        al=w.alive.clone()
        dr,hit,_=w.step(a)
        c.observe(a,al,dr)
        f=(w.meals>0)&~done
        key[f]=c.token[f]
        reward[f]=torch.where(c.valid[f],c.r[f],0.)
        done|=f
    w.pool.shutdown()
    old=new()
    for j in range(4):phase(old,9994200+10*k+j,96,True)
    out=[]
    for source in [new(),old]:
        for write in [False,True]:
            c=new()
            for name,v in vars(source).items():
                if torch.is_tensor(v):setattr(c,name,v.clone())
            if write:
                mask=reward>.15
                c.keys[mask,0]=key[mask]
                c.val[mask,0]=reward[mask]
                c.age[mask,0]=0.
            test=World(512,9994300+k)
            test.col.copy_(w.col)
            test.role.copy_(w.role)
            test.val.copy_(w.val)
            test.food=w.food.copy()
            import types
            sim=types.FunctionType(phase.__wrapped__.__code__,dict(phase.__wrapped__.__globals__,World=lambda n,s:test),argdefs=phase.__wrapped__.__defaults__)
            out.append(sim(c,seed,192,block=True))
            print(k,write,out[-1][done.cpu().numpy()].mean(0),flush=True)
    np.savez_compressed(dst/f'age8_replay{k}.npz',rows=out,eligible=done.cpu().numpy(),written=(reward>.15).cpu().numpy())
if __name__=='__main__':replay(int(sys.argv[1]))
