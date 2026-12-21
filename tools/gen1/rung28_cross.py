"""Post hoc only: hold all predictions, writes, keys and scores fixed for the same seed."""
from rung28 import *
@torch.no_grad()
def cross():
    net,g=parent('home12')
    v=torch.load(cache/'rung24base0.pt',map_location='cpu',weights_only=True)
    r=raw(8,'old',net);c=actor('K8',0)(net,512,g,'on')
    cuts=torch.tensor([gate(s) for s in (6,7,8)],device=M.DEV)
    stack=[]
    for step in v:
        x=step.to(M.DEV);q=x[:,:16];n=x[:,80:89];z=x[:,89:665].view(-1,64,9)
        def pick(other):
            return score(n,z+r(q,c.bank.read(q,other)),net.far[2].weight[:,:,None]).argmax(1)
        own=pick(False);swap=pick(True)
        stack.append(torch.cat([x[:,-7:],torch.stack([own,swap,n.std(1)],1)],1))
        c.bank.write(q,F.one_hot(x[:,-7].long(),9)*x[:,-6,None],10*x[:,-1])
    x=torch.cat(stack);x=x[x[:,1]>0]
    out=[]
    for cut in cuts:
        op=x[:,9]>cut
        a,t=[torch.where(op,x[:,j],x[:,0]) for j in (7,8)]
        m=x[:,2]>0;e=m&(x[:,4]>0)
        good=lambda action:((action[e]==4)==(x[e,6]>0)).float().mean()
        out.append([float(cut),float(op[~m].float().mean()),float((a[~m]==x[~m,0]).float().mean()),float(good(a)-good(t))])
    print(out)
    (dst/'rung28_gatecross.json').write_text(json.dumps(out))
if __name__=='__main__':cross()
