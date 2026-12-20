import sys,json,hashlib,subprocess
from rear2 import birth,Core,M,W,World,np,torch,dst
from assay import TestRoom
from joint4 import Native,model,anchor,desc

class Plastic(Native):
    def reset(self):
        super().reset()
        self.history=self.h.new_zeros(len(self.h),2)
        self.theta=self.h.new_zeros(3,3)
        self.fixed=False
        self.block=False
    def act(s,x):
        s.token,s.valid=anchor(x)
        v=s.history*0 if s.fixed else s.history
        coef=s.theta[0]+torch.tanh(v)@s.theta[1:]
        s.factor=coef.clamp(-2,2).exp()
        s.p=s.genes.origin+s.trace
        for k,key in enumerate(s.keys.unbind(1)):
            dw=s.genes.write(desc(x,key),s.val[:,k],s.age[:,k])
            s.p=s.p+dw*s.factor[:,0,None,None]
        return Core.act(s,x)
    def observe(s,a,al,change):
        keys,val,age=s.keys,s.val,s.age
        prev=s.trace.clone()
        super().observe(a,al,change)
        rate=(.302258*s.factor[:,2,None,None]).clamp(max=1)
        s.trace=prev+(s.trace-prev)*(rate/.302258)
        if s.block:
            s.keys,s.val=keys,val
        s.age=torch.where((s.age==0)&(not s.block),0.,age+s.factor[:,1,None])
        s.history+=torch.stack([change.abs(),change],1)

def make():
    net=birth()
    p=dst/'vital5_long.pt'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='153e4fe885cc2ebfe37ae8fcaf944da1e55be5713725f697525c9ed74b8a2762'
    return net,model(net,p)

def room(n,seed,law):
    return World(n,seed) if law=='color' else TestRoom(n,seed,law,0)

@torch.no_grad()
def practice(c,k,seed):
    laws=['color','place','time']
    scores=[]
    for j in range(3):
        w=room(len(c.h),seed+j,laws[(k+j)%3])
        total=0
        try:
            for t in range(96):
                a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
                al=w.alive.clone()
                dr,_,_=w.step(a)
                total=total+W.O.whole(w.store)
                c.observe(a,al,dr)
                w.store.clamp_min_(.5)
            assert w.alive.all()
            scores.append(float(total.mean()/96))
        finally:w.pool.shutdown()
    return scores

@torch.no_grad()
def train(i):
    net,g=make()
    rows=[]
    for k in range(4):
        import time
        path=dst/f'grow9_round{k-1}.json'
        if k:
            for _ in range(240):
                if path.exists():break
                time.sleep(1)
            parent=np.array(json.loads(path.read_text())['winner'])
        else:parent=np.zeros((3,3))
        theta=parent.copy()
        if i:
            theta+=np.random.default_rng(914+k*8+i).normal(size=(3,3))*np.array([[.055,.38,.12],[.32,1.3,.65],[.23,.8,.42]])*(.85**k)
        c=Plastic(net,128,g,'on')
        c.theta.copy_(torch.tensor(theta))
        seed=9995100+10*k
        q=practice(c,k,seed)
        w=room(128,seed+3,'color')
        total=0
        for t in range(192):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone()
            dr,_,_=w.step(a)
            total=total+W.O.whole(w.store)
            c.observe(a,al,dr)
        w.pool.shutdown()
        q.append(float(total.mean()/192))
        obj=float(np.average(q,weights=[1,1,1,4]))
        print(k,i,q,obj,flush=True)
        def save(name,data):
            tmp=name.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,indent=2));tmp.replace(name)
        def record(j):return dst/f'grow9_score{k}_{j}.json'
        save(record(i),dict(theta=theta.tolist(),whole=q,score=obj))
        if i==0:
            for _ in range(240):
                if all(record(j).exists() for j in range(4)):break
                time.sleep(1)
            scores=[json.loads(record(j).read_text()) for j in range(4)]
            win=max(scores,key=lambda r:r['score'])
            save(dst/f'grow9_round{k}.json',dict(winner=win['theta'],score=win['score']))
if __name__=='__main__':train(int(sys.argv[1]))
