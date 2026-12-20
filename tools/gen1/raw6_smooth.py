"""Marginalize the learned response over data, sharing identical basis for both features."""
import raw6_kernel as K
from raw6_graph import *
def predict(z,r):
    # Fit generic smooth additive responses. Pool displacement effects over
    # intrinsic activation variability within each action sign at inference.
    t=torch.linspace(-2,2,13,device=z.device)
    def basis(z):
        return torch.exp(-((z[...,:2,None]-t)/1.8)**2).flatten(-2)
    b=basis(z)
    ws=[]
    for sign in (1,-1):
        sel=z[:,2]*sign>0
        x=b[sel].double();y=r[sel].double()
        ws.append(torch.linalg.solve(x.T@x+35*torch.eye(x.shape[1],device=x.device),x.T@y))
    w=torch.stack(ws,1).float()
    def evalq(z):
        v=basis(z)@w
        return torch.where(z[...,2:3]>0,v[...,:1],v[...,1:])
    return evalq
if __name__=='__main__':
    src=inspect.getsource(K.fit).replace("f'k{span}.pt'","f's{span}.pt'").replace("range(1,2401)","range(1,3401)")
    ns=dict(globals());exec(src,ns);ns['fit']()
