"""Diagnostic only: five held motor choices then shared continuation policy."""
from impulse import *
@torch.no_grad()
def main():
    net=next(models())[2]
    n=256
    T=90
    W.L=T+20
    rows=[]
    for k in range(5):
        w=World(n,627090)
        agent=Impulse(net,n,'shadow')
        obs=[];ret=[]
        def act(t,lg,x,h):
            if k==0 and W.DARK<=t<=T:
                delta=agent.observe(x)
                agent.old=(*agent.cur,lg.argmax(1))
                if t==T:
                    obs.append((w.alive.clone(),lg[:,:5],delta[:,:5]))
                    for d in (delta,delta.roll(1,1)):
                        y=x[:,None].expand(-1,9,-1).clone()
                        y[:,:,:480]=(y[:,:,:480]+d).clamp(0,1)
                        y[:,:,M.R.FELT]=0
                        y[:,:,M.LAST]=0
                        y=y.flatten(0,1)
                        f=net.cell(y,h.repeat_interleave(9,0))
                        value=M.logits9(net,f,y).max(1).values.view(n,9)
                        obs.append((lg+(value-value.mean(1,keepdim=True)).clamp(-.12,.12))[:,:5])
            if t==T:
                if k==0: obs.append(x)
                else: assert torch.equal(x,ref)
            if t in (T+1,T+5):obs.append(x[:,:480])
            return torch.full((n,),k,device=M.DEV) if T<=t<T+5 else lg.argmax(1)
        def beat(b):
            if b.t>=T:ret.append(b.felt.clone())
        M.roll(net,w,act=act,beat=beat)
        w.pool.shutdown()
        if not k:
            (live,lg,d),choice,wrong,ref=obs[:4]
        rows.append((sum(v*M.R.FADE**j for j,v in enumerate(ret)),obs[-2],obs[-1],ret[0]))
    value,one,five,now=[torch.stack(v,1) for v in zip(*rows)]
    score=torch.stack([lg,choice,wrong],1)
    center=lambda v:(v-v.mean(1,keepdim=True))/agent.scale
    pred=center(d)
    def err(v):return v.square().mean((1,2))
    metrics=torch.stack([err(center(one)),err(center(one)-pred),err(center(five)),err(center(five)-pred)],1)
    save('held',dict(live=live.tolist(),value=value.tolist(),score=score.tolist(),now=now.tolist(),error=metrics.tolist()))
    for m in [live,live&(value.std(1)>.0001),live&(now.std(1)>.0001)]:
        a=score[m].argmax(2)
        print(m.sum().item(),(a!=a[:,:1]).sum(0).tolist(),value[m].gather(1,a).mean(0).tolist(),metrics[m].mean(0).tolist())
if __name__=='__main__':main()
