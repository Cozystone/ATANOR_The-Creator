"""Local E17 stress test. Not the evaluator's sealed run."""
from grow9_eval import *
import copy

def fork(w):
    b=copy.deepcopy(w,{id(w.pool):w.pool,id(w.m):w.m,id(w.d):[copy.copy(d) for d in w.d]})
    b.store=b.alive.float()*.5
    return b

def assign(w,law,k):
    rng=torch.Generator(device=M.DEV).manual_seed(9997100+k)
    if law=='order':
        w.map=torch.rand(w.n,9,device=M.DEV,generator=rng).argsort(1)%3
    else:
        w.role=torch.rand(w.n,3,device=M.DEV,generator=rng).argsort(1)
        w.val=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)[w.role]
        w.food=w.role.argmin(1).cpu().numpy()

def segment(w,c):
    first=torch.full((w.n,),96,device=M.DEV)
    for t in range(96):
        a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
        alive=w.alive.clone()
        before=w.meals.clone()
        dr,_,_=w.step(a)
        c.observe(a,alive,dr)
        first[(first==96)&(w.meals>before)&alive]=t
    return first.cpu().numpy()

@torch.no_grad()
def test(law,stable,n=128):
    net,g=make()
    c=candidate(net,g,n)
    w=room(n,9997050,law)
    out=[]
    try:
        for k in range(8):
            if k:
                if not stable:assign(w,law,k)
                def probe(mode):
                    b=fork(w)
                    assign(b,law,k)
                    return segment(b,copy_body(c,mode))
                arms=['carry'] if stable else ['carry','memory','all']
                row=np.stack([w.alive.cpu().numpy()]+[probe(a) for a in arms])
                print(law,stable,k,row.mean(1),flush=True)
                out.append(row)
            segment(w,c)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'grow9_seq_{law}_{stable}.npz',rows=out)
if __name__=='__main__':test(sys.argv[1],int(sys.argv[2]))
