from raw6_data import *
from joint4_train import Synapses
from joint4 import Native
import types
def project(x,g):
    return torch.stack([F.normalize(x,p=1)@g['axis'],(x@g['pc']).clamp_min(0),x[:,0]*0],1)
def learn():
    torch.manual_seed(906)
    net=birth().requires_grad_(False)
    u=torch.load(work/'raw.pt',weights_only=True,map_location=M.DEV)
    g=torch.load(work/'sense.pt',weights_only=True,map_location=M.DEV)
    x,y=u[:,141:].chunk(2,1)
    a=u[:,137].long();r=u[:,138]
    gram=x.T@x
    pc=torch.linalg.eigh(gram)[1][:,-1].abs()
    g['pc']=pc/pc.max()
    # Smooth discriminant weights using coactivation, no ordering of channels.
    sim=F.normalize(x,dim=0).T@F.normalize(x,dim=0)
    g['axis']=F.normalize(sim.clamp_min(0).pow(5),p=1)@g['axis']
    g['axis']*=.35/(F.normalize(x,p=1)@g['axis']).std()
    d=project(x,g);e=project(y,g)
    n=torch.bincount(a,minlength=9)
    quick=torch.bincount(a,(r.abs()>.15).float(),minlength=9)/n>.01
    support=(n>.05*len(u))&~quick
    def vec(d):
        return torch.stack([d[:,0]*2,d[:,1].log1p()*.65-1,u[:,139].sign()],1)
    z=vec(d);dz=vec(e)-z
    delta=[]
    for i in range(9):
        v=dz[(a==i)&(e[:,1]>1)&(d[:,1]>1)]
        delta.append(torch.stack([v[:,0].median(),v[:,1].clamp(-.3,.3).mean(),v.new_zeros(())]))
    delta=torch.stack(delta).nan_to_num()
    print('motion',delta,support)
    predictor=torch.nn.Sequential(torch.nn.Linear(3,32),torch.nn.Tanh(),torch.nn.Linear(32,1)).to(M.DEV)
    opt=torch.optim.AdamW(predictor.parameters(),lr=.006)
    for it in range(900):
        k=torch.randint(len(u),(4096,),device=M.DEV)
        loss=(predictor(z[k]).flatten()-r[k]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    for span in [1,2,4]:
        with torch.no_grad():
            v=predictor(z[:,None]+delta*span).squeeze(2).masked_fill(~support,-100.)
            target=v.argmax(1)
            print(span,torch.bincount(target,minlength=9))
        torch.manual_seed(505)
        m=Synapses(net)
        opt=torch.optim.Adam([dict(params=[m.origin],lr=.00008),dict(params=[m.slope],lr=.003),dict(params=[m.rates],lr=.004)])
        for step in range(1,3001):
            i=torch.randint(len(u),(1024,),device=M.DEV)
            h=u[i,:128];lg=u[i,128:137];b=target[i]
            dw=m.write(d[i],u[i,139],u[i,140])
            t=F.linear(h,net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]
            def far(w):return (torch.tanh(t+w)*net.far[2].weight[:,:,None]).sum(1)
            w0=net.far[0].weight[:,128:]
            on=lg+far(m.origin+dw)-far(w0)
            loss=F.relu(on.masked_fill(F.one_hot(b,9).bool(),-1e5).max(1).values-on.gather(1,b[:,None]).flatten()+.12)
            loss=(loss*(~quick[a[i]])).mean()+.07*dw.square().mean()+30*(m.origin-w0).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        torch.save(dict(g=g,state=m.state_dict()),work/f'{span}.pt')
        print(span,loss.item(),flush=True)
class Raw(Native):
    def act(s,x):
        s.token,s.valid,p,v=encode(x,s.genes.g)
        s.p=s.genes.origin+s.trace
        if s.on=='on':
            for k,key in enumerate(s.keys.unbind(1)):
                d=project(match(p,v,key),s.genes.g)
                s.p=s.p+s.genes.write(d,s.val[:,k],s.age[:,k])
        return Core.act(s,x)
fn=life.__wrapped__
sim=torch.no_grad()(types.FunctionType(fn.__code__,dict(fn.__globals__,Core=Raw),argdefs=fn.__defaults__))
def load_raw(net,path):
    data=torch.load(path,map_location=M.DEV,weights_only=True)
    m=Synapses(net);m.load_state_dict(data['state']);m.g=data['g']
    return m.eval()
def dev(tag):
    net=birth()
    m=load_raw(net,work/f'{tag}.pt')
    for arm in ['on','off']:
        l,y=sim(net,m,arm,9992000,256,384,None,None,False)
        v=[float(y.mean()),float(l[:,192:,0].mean())]
        print(tag,arm,v,flush=True)
        (dst/f'raw6_{tag}_{arm}.json').write_text(json.dumps(v))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='fit':learn()
        else:dev(arg)
