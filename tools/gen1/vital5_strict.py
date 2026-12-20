"""No action label or logit matching on ties. Proximal cost on parameter displacements only."""
from vital5_smooth import regress
from vital5 import *
def fit():
    net=birth().requires_grad_(False)
    data=torch.load(cache/'joint4_data.pt',map_location=M.DEV,weights_only=True)
    q=regress(data,1)
    torch.manual_seed(505)
    m=Synapses(net)
    opt=torch.optim.Adam([dict(params=[m.origin],lr=.00008),dict(params=[m.slope],lr=.003),dict(params=[m.rates],lr=.004)])
    for step in range(1,1501):
        i=torch.randint(len(data),(1024,),device=M.DEV)
        u=data[i];h=u[:,:128];lg=u[:,128:137]
        dw=m.write(u[:,139:142],u[:,145],u[:,146])
        z=F.linear(h,net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]
        def far(w):return (torch.tanh(z+w)*net.far[2].weight[:,:,None]).sum(1)
        w0=net.far[0].weight[:,128:]
        on=lg+far(m.origin+dw)-far(w0)
        v=q[i]
        best=v.argmax(1)
        loss=F.relu(on.masked_fill(F.one_hot(best,9).bool(),-1e5).max(1).values-on.gather(1,best[:,None]).flatten()+.12)
        loss=(loss*(v.max(1).values>v.min(1).values)).mean()+.07*dw.square().mean()+30*(m.origin-w0).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        m.slope[0].mul_(1.4);m.slope[1].mul_(.2)
    torch.save(m.state_dict(),dst/'vital5_strict.pt')
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:
        import vital5_check as v
        import inspect
        ns=dict(vars(v))
        exec(inspect.getsource(v.check).replace("'vital5.pt'","'vital5_strict.pt'").replace("p={'teacher'", "p={'strict':'on','strictOff':'off','strictLoop':'loop','teacher'"),ns)
        for arm in sys.argv[1:]:ns['check'](arm)
