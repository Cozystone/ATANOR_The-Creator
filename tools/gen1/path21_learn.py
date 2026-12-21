from path21 import *
class Learn(Agent):
    rate=0.
    donor=False
    def act(s,x):
        s.obs=x
        return super().act(x)
    def observe(s,a,al,dr):
        super().observe(a,al,dr)
        if not s.rate:return
        j=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)
        ha=torch.cat([s.h,s.eye[a]],1)
        error=s.r-s.net.fore(ha,s.obs)[:,480]
        if s.donor:
            i=torch.where(al)[0]
            error[i]=error[i.roll(1)]
        s.trace.add_(s.rate*error.clamp(-1,1)[:,None,None]*j*s.last[:,None])
@torch.no_grad()
def run(seed,n,rate,donor,swap):
    net,g=get('t')
    w=room(n,seed,'color')
    c=Learn(net,n,g,'on')
    c.rate=rate;c.donor=donor
    try:
        play(w,c,96)
        if swap:change(w,'color',seed+100)
        y,_=play(w,c,288)
        return torch.stack([y[:,-1,1],y[:,:96,4].amax(1),y[:,:,0].mean(1)],1).numpy()
    finally:w.pool.shutdown()
if __name__=='__main__':
    import sys
    if sys.argv[1]=='pilot':
        for r in [0,.25,1.,.06]:
            print(r,run(212100,256,r,False,True).mean(0),flush=True)
    else:
        rate=float(sys.argv[1]);swap=int(sys.argv[2])
        data=[]
        for j in range(4):
            rows=np.stack([run(212200+j,512,r,d,swap) for r,d in [(0,False),(rate,False),(rate,True)]])
            data.append(rows)
            print(j,rows.mean(1),flush=True)
        a=np.concatenate(data,1)
        np.savez_compressed(dst/f'path21_test{swap}.npz',rows=a)
        print(a.mean(1),[[ci(x) for x in (a[1]-a[k]).T] for k in (0,2)])
