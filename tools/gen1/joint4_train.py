"""Joint differentiation through writes to far.0 and its inherited weights."""
from joint4_data import *
class Synapses(torch.nn.Module):
    def __init__(s,net):
        super().__init__()
        # Native action columns and inherited metaplasticity at those same connections.
        s.origin=torch.nn.Parameter(net.far[0].weight[:,128:].detach().clone())
        s.slope=torch.nn.Parameter(torch.zeros(2,17,64,9,device=M.DEV))
        s.rates=torch.nn.Parameter(torch.tensor([1.,.5,2.,.0],device=M.DEV))
    def write(s,d,outcome,age):
        angle,size,sim=d.unbind(1)
        k=torch.arange(-8,9,device=d.device)*.1
        gain,scale,width,ret=s.rates.unbind()
        amp=(outcome.abs()*gain.exp()).tanh()*torch.exp(-age*torch.nn.functional.softplus(ret)*.001)
        amp=amp*(size*scale.exp()).tanh()
        basis=torch.softmax(-((angle[:,None]-k)*width.exp()).square(),1)
        basis=basis*amp[:,None]
        return (torch.cat([basis*(outcome>0)[:,None],basis*(outcome<0)[:,None]],1)@s.slope.flatten(0,1).flatten(1)).reshape(-1,64,9)
def objective(u):
    # Infer effects without naming a motor. Fit continuation from observed changes.
    valid=(u[:,140]>=2)&(u[:,143]>=2)
    x=u[valid];act=x[:,137].long()
    counts=torch.bincount(act,minlength=9)
    turn=torch.stack([(x[act==a,139]-x[act==a,142]).median() for a in range(9)])
    contact=torch.bincount(x[x[:,138].abs()>.15,137].long(),minlength=9)>0
    center=x[x[:,138].abs()>.15,139].median()
    width=(x[x[:,138].abs()>.15,139]-center).abs().median()
    growth=torch.stack([((x[act==a,143]-x[act==a,140])/x[act==a,140]).clamp(-.5,.5).mean() for a in range(9)])
    # Estimate opposed displacement relative to common drift.
    ok=(counts>counts.sum()*.05)&~contact
    drift=turn[ok].median()
    turn=turn-drift
    turn=turn/turn.abs().max().clamp_min(.01)
    print('measured',turn,growth,contact,ok)
    return turn,growth,center,width,contact,ok
def train():
    torch.manual_seed(343);net=birth().requires_grad_(False)
    u=torch.load(cache/'joint4_data.pt',weights_only=True,map_location=M.DEV)
    turn,growth,center,width,contact,ok=objective(u)
    # Estimate next-view overlap with recovered bodily outcomes.
    for q,span in enumerate((1.5,2.5)):
        model=Synapses(net)
        opt=torch.optim.Adam([dict(params=[model.origin],lr=.00015),dict(params=[model.slope],lr=.003),dict(params=[model.rates],lr=.005)])
        for it in range(601):
            a=u[torch.randint(len(u),(1024,),device=M.DEV)]
            h=a[:,:128];lg=a[:,128:137];d=a[:,139:142];o=a[:,145];age=a[:,146]
            act=lg.argmax(1)
            err=d[:,0,None]-center
            dist=(err-turn*width*span).abs()
            score=-(dist/width).square()+growth*5
            score=score.masked_fill(~ok,-1.e5)
            # Negative outcomes: only observed alternatives with low repeat overlap.
            neg=(dist/width).square().clamp_max(6).masked_fill(~ok,-1.e5)
            target=torch.where(o>0,score.argmax(1),neg.argmax(1))
            keep=contact[act]&(o>0)
            target=torch.where(keep,act,target)
            weight=torch.where(o>0,1.,.3*(err[:,0].abs()<width))
            z=F.linear(h,net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]
            def far(w):return (torch.tanh(z+w)*net.far[2].weight[:,:,None]).sum(1)
            initial=far(net.far[0].weight[:,128:])
            off=lg+far(model.origin)-initial
            dw=model.write(d,o,age)
            on=lg+far(model.origin+dw)-initial
            margin=F.relu(on.masked_fill(F.one_hot(target,9).bool(),-1e5).max(1).values-on.gather(1,target[:,None]).squeeze(1)+.12)
            loss=(weight*margin).mean()+.07*dw.square().mean()+30*(off-lg).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if it in (100,300,600):
                print(q,it,loss.item(),model.rates.tolist(),(model.origin-net.far[0].weight[:,128:]).norm().item(),flush=True)
                torch.save(model.state_dict(),cache/f'joint4_{q}_{it}.pt')
if __name__=='__main__':train()
