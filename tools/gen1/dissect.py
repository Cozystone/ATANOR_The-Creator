"""Frozen animal; intervention confined to evaluation twins."""
from assay import TestRoom, Learner, M, torch, np, models, verify, dst, sys

class Probe(TestRoom):
    def step(self,a):
        prev=self.previous
        out=super().step(a)
        if self.t>96:
            self.log.append(torch.stack([a,prev,out[1],self.alive.long()],1))
        return out

@torch.no_grad()
def measure(net,seed,mask):
    n=512
    w=Probe(n,seed,'order',96)
    w.log=[]
    old=Learner(n,'learned')
    new=Learner(n,'learned')
    guide=Learner(n,'learned')
    stamps=[]
    def choose(t,lg,x,h):
        if t in (96,160):
            stamps.append(torch.stack([w.alive.float(),w.meals,w.harms,w.store],1))
        if t<96:return old.score(x,lg).argmax(1)
        if t==96:
            for bit,names in enumerate(('keys val ptr','sums n lastflow','pre use horizon center level prev')):
                if mask&(1<<bit):
                    for name in names.split():setattr(new,name,getattr(old,name))
        a=new.score(x,lg).argmax(1)
        if mask==15 and t<160:return guide.score(x,lg).argmax(1)
        return a
    M.roll(net,w,act=choose)
    w.pool.shutdown()
    stamps.append(torch.stack([w.alive.float(),w.meals,w.harms,w.store],1))
    rows=torch.stack(stamps,1).cpu().numpy()
    log=torch.stack(w.log,1).cpu().numpy().astype('int8')
    if seed==6802100 and mask in (0,7):
        ref=np.load(dst/('order_'+('carry' if mask else 'fresh')+'.npz'))['rows']
        np.testing.assert_allclose(rows,ref[:,[0,2,4]],atol=1e-6)
    np.savez_compressed(dst/f'dx{seed}_{mask}.npz',rows=rows,log=log)
    print(seed,mask,rows[:,-1,0].sum(),flush=True)

if __name__=='__main__':
    verify()
    net=next(models())[2]
    for mask in [0,7,6,5,3,1,2,4,15]:
        measure(net,int(sys.argv[1]),mask)
