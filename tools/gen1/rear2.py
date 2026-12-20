"""Inherited plasticity of native far.0 columns. No inference path besides u600."""
from assay import M,W,World,torch,np,dst,verify,hashlib,json
from resume601 import load
import sys
def birth():
    verify()
    src=dst/'resume601_origin.pt'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='91185b3c48529787f49360b81797672090e868517361889d95c6ad74cf095567'
    return load(src)[0].eval()
class Core:
    def __init__(s,net,n,genes,on=True):
        s.net=net;s.genes=genes;s.on=on
        s.eye=torch.eye(9,device=M.DEV)
        s.h=s.eye.new_zeros(n,128)
        s.r=s.h[:,0];s.last=s.h[:,:9]
        s.base=net.far[0].weight[:,128:].detach()
        s.reset()
    def reset(s):
        s.p=s.base.repeat(len(s.h),1,1)
        s.freq=torch.zeros_like(s.last);s.elig=s.p*0;s.long=s.p*0
    def act(s,x):
        m=s.net;s.h=m.cell(x,s.h)
        ha=torch.cat([s.h[:,None].expand(-1,9,-1),s.eye.expand(len(x),-1,-1)],2)
        near=m.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
        unit=((m.far[0].bias+s.h@m.far[0].weight[:,:128].T)[:,:,None]+s.p).tanh()
        far=(unit*m.far[2].weight[:,:,None]).sum(1)+m.far[2].bias
        s.j=(1-unit.square())*m.far[2].weight[:,:,None]
        return (near+far).argmax(1)
    def observe(s,a,al,change):
        s.r=10*change;s.last=s.eye[a]*al[:,None]
        if not s.on:return
        use,tau,power,speed,pre,at,decay=s.genes
        j=s.j/s.j.square().sum(1,keepdim=True).clamp_min(.05)
        event=s.r.clamp(-1,1)[:,None,None]
        local=j*s.last[:,None]
        s.long.mul_(decay).add_(event*(pre*s.elig+at*local))
        s.elig.lerp_(local,.35)
        s.freq.lerp_(s.last,tau)
        s.p.lerp_(s.base+s.long.clamp(-.25,.25)-use*j*s.freq[:,None].pow(power),speed)
@torch.no_grad()
def life(net,genes,on,seed,n=128,T=384,world=None,reset=None,record=False):
    c=Core(net,n,genes,on);w=World(n,seed) if world is None else world
    log=[];cols=W.O.COLS.to(M.DEV);idx=torch.arange(n,device=M.DEV)
    for t in range(T):
        if t==reset:c.reset()
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        a=c.act(x);al=w.alive.clone();st=w.store.clone()
        if record:
            _,d,peer=w._rays(w.eye,w.gaze[:,None]-cols[None])
            z,k=d.min(1)
            far=w._dbfar.gather(1,k[:,None])[:,0]*cols.cos()
            zn=(z*cols.cos()).clamp_min(.05)
            lo=-W.O.FY*(w.box_h-W.O.EYE)
            top=torch.minimum(lo/zn,lo/far.clamp_min(.05))
            bottom=W.O.FY*W.O.EYE/zn
            bias=.5-W.O.HOR+(W.O.FY*w.pitch.tan())[:,None]
            pixels=((bottom-bias).floor().clamp(-1,39)-(top-bias).ceil().clamp(0,40)+1).clamp_min(0)
            count=torch.zeros(n,3,device=M.DEV).scatter_add_(1,w.role.gather(1,k),torch.where(z.isfinite()&(z<=peer),pixels,0))
            _,d,peer=w._rays(w.pos,w.yaw[:,None]);dist,obj=d[:,:,0].min(1)
            reach=torch.where((dist<=W.REACH)&(dist<peer[:,0]),w.role[idx,obj],3)
        dr,hit,_=w.step(a)
        c.observe(a,al,dr)
        contact=torch.where(hit>=0,w.role[idx,hit],3)
        log.append(torch.stack([al,a,st,c.r,reach if record else w.alive,contact,*count.unbind(1)] if record else [al,a,st,c.r,w.alive,contact],1))
    w.pool.shutdown()
    return torch.stack(log,1).cpu().numpy(),w.alive.cpu().numpy()
def metrics(result):
    l,y=result
    return np.array([y.mean(),l[:,192:,0].mean(),((l[:,:,2]<.3)&(l[:,:,5]==0)).sum()/len(l)])
def train():
    net=birth();rng=np.random.default_rng(29731)
    def child(g):
        s=np.array([1.6,.04,1,.12,.6,.35,.02])
        return np.clip(np.array(g)+rng.normal(size=7)*s,[0,.01,1,.03,-2,-1,.9],[10,.3,7,.7,2,1,.999]).round(6).tolist()
    pop=[[4.,.06,4.,.15,0.,0.,.98],[4.,.06,4.,.15,.6,.2,.98]]
    pop+=[child(pop[1]) for _ in range(6)]
    rows=[]
    for stage,n in enumerate([128,128,512]):
        seed=9981000+stage
        ref=metrics(life(net,pop[0],False,seed,n))
        rank=[]
        for j,g in enumerate(pop):
            v=metrics(life(net,g,True,seed,n));d=v-ref
            score=d[:2].mean()
            rank.append((score,d[2],-j))
            rows.append(dict(stage=stage,seed=seed,n=n,genes=g,off=ref.tolist(),on=v.tolist(),score=score))
            print(stage,j,v,ref,score,flush=True)
        pop=[pop[-j] for _,_,j in sorted(rank,reverse=True)[:2]]
        if stage==0:pop+=[child(pop[j%2]) for j in range(6)]
        (dst/'rear2_train.json').write_text(json.dumps(dict(rows=rows,genes=pop[0]),indent=2))
if __name__=='__main__':train()
