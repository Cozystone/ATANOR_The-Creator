"""Offline model-based improvement. Utility only comes from recorded delta whole."""
from joint4 import birth,cache,dst,torch,M,Synapses,model,life,np,json,sys,F
work=cache/'vital5'
work.mkdir(exist_ok=True)
def grid(x,y):
    return ((x*10).round().long()+9).clamp(0,18)*10+(y.clamp_min(1).log2()*1.3).round().long().clamp(0,9)
def estimate(u,horizon):
    a=u[:,137].long();r=u[:,138];f=u[:,139];size=u[:,140]
    n=torch.bincount(a,minlength=9)
    shock=torch.bincount(a,(r.abs()>.15).float(),minlength=9)/n
    quick=shock>.01
    support=(n>.05*len(u))&~quick
    # Fit expected bodily change for one subsequent decision under observed behaviour.
    state=grid(f,size)+190*(u[:,145]<0).long()
    count=torch.bincount(state,minlength=380)
    total=torch.bincount(state,r,minlength=380)
    prior=r.mean()
    value=((total+25*prior)/(count+25)).reshape(2,19,10)
    # Smooth in both directions, no preferred coordinate.
    value=F.avg_pool2d(F.pad(value[None],(1,1,1,1),mode='replicate'),3,1)[0].flatten()
    qs=[]
    for i in range(9):
        valid=(a==i)&(size>=2)&(u[:,143]>=2)
        dx=(u[valid,142]-f[valid]).median()
        dy=(u[valid,143]/size[valid]).log().clamp(-.45,.45).mean()
        pred=0.
        for t in range(1,horizon+1):
            after=grid(f+t*dx,size*(dy*t).exp())+190*(u[:,145]<0).long()
            pred=pred+value[after]/horizon
        qs.append(pred)
    q=torch.stack(qs,1).masked_fill(~support,-100.)
    # Retain habitual action when it has direct impact. Only improve delayed actions.
    q[quick[a]]=0
    return q
def train():
    net=birth().requires_grad_(False)
    data=torch.load(cache/'joint4_data.pt',map_location=M.DEV,weights_only=True)
    for horizon in (2,5):
        q=estimate(data,horizon)
        torch.manual_seed(505)
        m=Synapses(net)
        opt=torch.optim.Adam([dict(params=[m.origin],lr=.00008),dict(params=[m.slope],lr=.003),dict(params=[m.rates],lr=.004)])
        for step in range(1,1501):
            ix=torch.randint(len(data),(1024,),device=M.DEV)
            u=data[ix];h=u[:,:128];lg=u[:,128:137]
            dw=m.write(u[:,139:142],u[:,145],u[:,146])
            z=F.linear(h,net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]
            def far(w):return (torch.tanh(z+w)*net.far[2].weight[:,:,None]).sum(1)
            initial=far(net.far[0].weight[:,128:])
            off=lg+far(m.origin)-initial
            on=lg+far(m.origin+dw)-initial
            v=q[ix]
            best=v.argmax(1)
            act=lg.argmax(1)
            target=torch.where(v.max(1).values==v.min(1).values,act,best)
            margin=F.relu(on.masked_fill(F.one_hot(target,9).bool(),-1e5).max(1).values-on.gather(1,target[:,None]).flatten()+.12)
            loss=margin.mean()+.07*dw.square().mean()+30*(off-lg).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if step in (750,1500):
                print(horizon,step,loss.item(),flush=True)
                torch.save(m.state_dict(),work/f'{horizon}_{step}.pt')
def assess(tag):
    net=birth()
    m=Synapses(net) if tag=='base' else model(net,work/(tag+'.pt'))
    res={}
    for arm in (['off'] if tag=='base' else ['on','off']):
        l,y=life(net,m,arm,9991200,256,384,None,None,False)
        res[arm]=[float(y.mean()),float(l[:,192:,0].mean())]
        print(tag,arm,res[arm],flush=True)
    (dst/f'vital5_{tag}.json').write_text(json.dumps(res))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='train':train()
        else:assess(tag)
