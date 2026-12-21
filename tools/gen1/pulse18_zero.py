"""Zero coefficient identity and gradient audit only, never step a new optimizer."""
from pulse18 import *
net,opt,g=origin()
w=W.World(32,seed=181001)
D=M.live(net,w,g,sample=0.)
w.pool.shutdown()
alpha=torch.nn.Parameter(torch.zeros(128,128,device=M.DEV))
gate=torch.nn.Linear(1,2,device=M.DEV)
def replay(active):
    h=torch.zeros(32,128,device=M.DEV)
    tr=h.new_zeros(32,128,128)
    out=[]
    for t,x in enumerate(D['X']):
        new=net.cell(x,h)
        if active:
            # Add to candidate preactivation via exact residual from native GRU gates.
            i=torch.nn.functional.linear(x,net.cell.weight_ih,net.cell.bias_ih).chunk(3,1)
            j=torch.nn.functional.linear(h,net.cell.weight_hh,net.cell.bias_hh).chunk(3,1)
            r,z=(i[0]+j[0]).sigmoid(),(i[1]+j[1]).sigmoid()
            u=i[2]+r*j[2]
            change=((alpha*tr)*h[:,None,:]).sum(2)
            new=new+(1-z)*((u+r*change).tanh()-u.tanh())
            decay,mod=gate(D['F'][t,:,None]).unbind(1)
            tr=torch.lerp(tr,new[:,:,None]*h[:,None,:]*mod.tanh()[:,None,None],decay.sigmoid()[:,None,None])
        h=new
        out.append(h)
    return torch.stack(out)
with torch.no_grad():
    ref=replay(False)
    y=replay(True)
    assert torch.equal(ref,y)
# Use an actual one-step discrepancy to audit the path into alpha.
for p in net.parameters():p.requires_grad_(False)
old=D
D={k:v[:96] for k,v in old.items()}
y=replay(True)
ha=torch.cat([y[:-1],torch.nn.functional.one_hot(D['A'][:-1],9).float()],2)
err=(net.fore(ha,D['X'][:-1])-D['X'][1:]).square()
mask=D['AL'][:-1].float()
norms={}
for name,loss in [('felt',err[:,:,480]),('picture',err[:,:,:480].mean(2))]:
    grad=torch.autograd.grad((loss*mask).sum()/mask.sum(),alpha,retain_graph=True)[0]
    norms[name]=grad.norm().item()
print(norms)
(dst/'pulse18_zero.json').write_text(json.dumps(dict(identical=True,steps=len(ref),n=32,grad=norms)))
