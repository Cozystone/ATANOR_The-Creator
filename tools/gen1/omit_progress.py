"""Fast synaptic adaptation in the existing action columns. No hardcoded command identity."""
from omit_core import *
class Progress(Doubt):
    def adapt(self,x,g,r,al):
        s=self
        n=len(r)
        if not hasattr(s,'positive'):
            s.positive=torch.zeros_like(g.n)
            s.previous=torch.zeros_like(g.n)
            s.gap=torch.zeros_like(r)
        s.gap=torch.where(r>0,0,s.gap+1)
        s.positive+=s.previous*(r>0)[:,None]
        s.previous=g.horizon.clone()
        # The key, bearing and retinal shift coordinates are the original ones.
        p=x[:,:480].reshape(n,3,160).transpose(1,2)
        sim=torch.nn.functional.normalize(p,dim=2)@g.keys.mT
        seen=(sim>.996)&(p.amax(2)>.68)[:,:,None]&(torch.arange(160,device=x.device)[None,:,None]>=48)
        hit=(seen&(g.val[:,None]>0)).any(2)
        ang=x[:,491,None]*1.571-(torch.arange(160,device=x.device)%16-7.5)*.085
        mass=hit.sum(1)
        err=(ang*hit).sum(1)/mass.clamp_min(1)-g.center
        move=g.sums[:,:,0]/(1+g.n)
        prior=s.positive if 'positive' in s.mode else g.pre
        prior=prior.masked_fill(g.use>0,0)
        prior=prior/prior.amax(1,True).clamp_min(.01)
        if 'swap' in s.mode:move=move.roll(1,1);prior=prior.roll(1,1)
        if 'noprior' in s.mode:prior=prior*0
        span=move.abs().amax(1,True).clamp_min(.035)
        # Deficit gates replacement of an unsuccessful old prediction.
        residual=err[:,None]-move/span*.36
        utility=-(residual/.25).square()+prior*.9
        q=torch.softmax(utility.masked_fill((g.use>0)|(g.n<1),-1000)*3,1)
        q=q.masked_fill((g.use>0)|(g.n<1),0)
        drive=1-torch.exp(-s.gap/24)
        if 'flat' in s.mode:drive=torch.ones_like(drive)
        if 'body' in s.mode:drive=1-x[:,481]
        if 'inv' in s.mode:drive=1-drive
        if 'zero' in s.mode:drive=drive*0
        # Write by projecting the prediction residual into the original Jacobian.
        grad=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)
        eligibility=q*(mass[:,None]/2).clamp_max(1)
        dw=s.rate*drive[:,None,None]*eligibility[:,None]*grad
        s.p.lerp_(s.W+dw,1. if "now" in s.mode else .65)
@torch.no_grad()
def run(net,mode,rate,seed,n=512,T=384):
    w=World(n,seed);g=Learner(n,'learned');c=Progress(net,n,mode,rate)
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9];eye=torch.eye(9,device=h.device)
    log=[];ends=[]
    for t in range(T):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        j=torch.cat([h[:,None].expand(-1,9,-1),eye.expand(n,-1,-1)],2)
        z=net.pre(j)[:,:,480]+c.predict(h)
        scored=g.score(x,z)
        a=scored.argmax(1)
        al=w.alive.clone();store=w.store.clone()
        c.adapt(x,g,r,al)
        if 'now' in mode:
            shift=c.predict(h)-(z-net.pre(j)[:,:,480])
            changed=(scored+shift).argmax(1)
            a=torch.where((g.use[g.i,a]>0)&('free' not in mode),a,changed)
            c.p.copy_(c.W[None])
        last=eye[a]*al[:,None]
        r=10*w.step(a)[0]
        log.append(torch.stack([al,a,store,r,w.meals,w.harms],1))
        if (t+1)%384==0:
            y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
            ends.append(y);print(seed,mode,rate,t+1,y.sum(0),flush=True)
    w.pool.shutdown()
    np.savez_compressed(dst/f'omit_{seed}_{mode}_{rate}.npz',y=ends[0],ends=np.stack(ends),log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for k in range(int(sys.argv[1]),int(sys.argv[2])):
        for arg in sys.argv[3:]:
            m,r=arg.split(':');run(net,m,float(r),k,T=768 if k>=9960300 else 384)
