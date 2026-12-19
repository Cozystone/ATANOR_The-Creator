"""Same histories, five forced actions, then the unchanged policy."""
import cohort
from cohort import dst
from motor import *
from route import Route
from readout import ci

@torch.no_grad()
def audit():
    net=next(models())[2]
    rows=[]
    n=384
    W.L=110
    for j in range(10):
        values=[];shifts=[]
        for k in range(5):
            w=World(n,4623000+j)
            trace=[];r=[]
            def act(t,lg,x,h):
                if k==0 and t<=90:trace.append(torch.cat([x,lg],1))
                if t==90:
                    if k==0:trace.append(w.alive.clone())
                    else:assert torch.equal(x,s[-1,:,:497])
                if t==91:trace.append(x)
                return torch.full_like(lg[:,0],k,dtype=torch.long) if 90<=t<95 else lg.argmax(1)
            def beat(b):
                if b.t>=90:r.append(b.r)
            M.roll(net,w,act=act,beat=beat)
            w.pool.shutdown()
            x=trace.pop()
            if k==0:
                live=trace.pop()
                s=torch.stack(trace)
                lg=s[-1,:,497:]
                preds=[lg[:,:5].argmax(1)]
                for ag in [Route(n,'route'),Learner(n,'wrong'),Learner(n,'learned')]:
                    for row in s:pred=ag.score(row[:,:497],row[:,497:])
                    preds.append(pred[:,:5].argmax(1))
                p=ag.predicted[:,:5]
                history=ag.prev
            ag.prev=history
            ag.score(x,lg)
            shifts.append(ag.lastflow[:,0].clone())
            values.append(torch.where(w.alive,sum(r),-2.))
        v=torch.stack(values,1)
        y=torch.stack(shifts,1)
        center=lambda z:z-z.mean(1,True)
        err=lambda z:center(y-z).square().mean(1)
        batch=torch.cat([v,torch.stack(preds+[err(0),err(p),err(p.roll(1,1))],1)],1)
        rows.extend(batch[live].cpu().tolist())
        a=np.array(rows)
        m=a[:,:5].std(1,ddof=1)>1e-4
        print(j,m.sum(),flush=True)
        if m.sum()>=1100:break
    np.savetxt(dst/'forced.csv',a,fmt='%.10g',delimiter=',',header='v0,v1,v2,v3,v4,base,route,wrong,learned,zero,forecast,shift')
def report():
    a=np.loadtxt(dst/'forced.csv',delimiter=',')
    print('Motion',len(a),a[:,-3:].mean(0),ci(a[:,-3]-a[:,-2]))
    a=a[a[:,:5].std(1,ddof=1)>1e-4]
    v=a[:,:5]
    acts=a[:,5:9].astype(int)
    g=v.max(1,keepdims=True)-np.take_along_axis(v,acts,axis=1)
    loss=g/(v.max(1)-v.mean(1))[:,None]
    print('choices',len(v),(g==0).mean(0),loss.mean(0),[ci(loss[:,j]-loss[:,3]) for j in range(3)])
    print('change,better,worse',sum(acts[:,0]!=acts[:,3]),sum(g[:,3]<g[:,0]),sum(g[:,3]>g[:,0]))
if __name__=='__main__':
    if 'collect' in sys.argv:audit()
    report()
