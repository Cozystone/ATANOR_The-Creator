from rear2 import birth,Core,M,World,torch,np,dst,sys,json,metrics
from rear2 import life as rollout
import types
BASE=[2.866478,.138303,5.158334,.302258,0.,0.,.999]
class Plastic(Core):
    def reset(s):
        super().reset()
        s.mean=s.p*0
        s.fast=s.p*0
    def observe(s,a,al,change):
        s.r=10*change;s.last=s.eye[a]*al[:,None]
        if not s.on:return
        use,tau,power,speed,_,_,_=BASE
        pre,at,decay,rate,slow,center,negative=s.genes
        j=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)
        s.mean.lerp_(j,.06)
        v=j-center*s.mean
        chosen=s.last[:,None]
        local=v*(chosen-chosen.mean(2,True))
        event=s.r.clamp(-1,1)
        event=torch.where(event<0,event*negative,event)
        s.long.mul_(decay).add_(event[:,None,None]*(pre*(s.elig-slow*s.fast)+at*local))
        s.fast.lerp_(local,.06)
        s.elig.lerp_(local,rate)
        s.freq.lerp_(s.last,tau)
        s.p.lerp_(s.base+s.long.clamp(-.25,.25)-use*j*s.freq[:,None].pow(power),speed)
# Same simulator readout and controller; replace only the class binding in this call.
life=types.FunctionType(rollout.__wrapped__.__code__,dict(rollout.__wrapped__.__globals__,Core=Plastic),argdefs=rollout.__wrapped__.__defaults__)
life=torch.no_grad()(life)
def train():
    net=birth();rng=np.random.default_rng(71533)
    def child(g):
        return np.clip(np.array(g)+rng.normal(size=7)*[1.3,.75,.035,.22,.4,.32,.55],[-5,-3,.8,.05,0,0,0],[5,3,.999,.99,1,1,2]).round(6).tolist()
    pop=[[1.,.25,.98,.5,.5,.8,1.],[-1.,-.25,.98,.5,.5,.8,1.]]
    pop+=[child(pop[j%2]) for j in range(6)]
    rows=[]
    for stage,n in enumerate([128,128,512]):
        seed=9982000+stage
        off=metrics(life(net,pop[0],False,seed,n))
        ctrl=metrics(life(net,[0.,0.,.98,.5,.5,.8,1.],True,seed,n))
        rank=[]
        for j,g in enumerate(pop):
            v=metrics(life(net,g,True,seed,n))
            score=v[:2].mean()-max(off[:2].mean(),ctrl[:2].mean())
            rank.append((score,v[2],-j))
            rows.append(dict(stage=stage,seed=seed,n=n,genes=g,off=off.tolist(),ctrl=ctrl.tolist(),on=v.tolist(),score=score))
            print(stage,j,v,ctrl,off,score,flush=True)
        pop=[pop[-j] for _,_,j in sorted(rank,reverse=True)[:2]]
        if stage==0:pop+=[child(pop[j%2]) for j in range(6)]
        (dst/'rear3_train.json').write_text(json.dumps(dict(rows=rows,genes=pop[0]),indent=2))
if __name__=='__main__':train()
