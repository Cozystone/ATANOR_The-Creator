"""Read-only opportunity accounting. Identifiers remain in the evaluator."""
from impulse import *
@torch.no_grad()
def audit(mode):
    net=next(models())[2]
    rows=[]
    for seed in range(628100,628104):
        n=64
        w=World(n,seed)
        agent=Impulse(net,n,mode)
        past=torch.zeros((n,3),device=M.DEV,dtype=torch.bool)
        i=torch.arange(n,device=M.DEV)
        tally=torch.zeros((n,2,3,5),device=M.DEV)
        last=torch.full((n,),-1,device=M.DEV)
        def choose(t,lg,x,h):
            baseact=lg.argmax(1)
            a=baseact if mode=='base' else agent(t,lg,x,h)
            # Only the evaluator reads the exact hand ray, after the decision.
            _,db,dp=w._rays(w.pos,w.yaw[:,None])
            dist,k=db[:,:,0].min(1)
            can=w.alive&(t>=W.DARK)&(dist<=W.REACH)&(dist<dp[:,0])
            obj=torch.where(can,k,-1)
            known=past[i,k].long()
            key=(i,known,w.role[i,k])
            first=can&(last!=obj)
            tally[key]+=torch.stack([first,first&(a==4),first&(baseact!=a),can,can&(a==4)],1).float()
            last.copy_(obj)
            past[i,k]|=can&(a==4)
            return a
        M.roll(net,w,act=choose)
        w.pool.shutdown()
        rows.extend(tally.cpu().tolist())
    print(mode,np.array(rows).sum(0),flush=True)
    save('contact_'+mode,rows)
if __name__=='__main__':
    for mode in ('base','impulse','wrong'):audit(mode)
