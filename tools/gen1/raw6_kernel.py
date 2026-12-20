"""Ridge fit on a generic isotropic kernel grid, no hand-specified polynomial."""
from raw6_graph import *
def predict(z,r):
    # RBF features shared over axis directions, separate fit per previous outcome.
    centers=torch.cartesian_prod(*[torch.linspace(-2,2,7,device=z.device)]*2)
    def basis(z):
        return torch.exp(-((z[...,None,:2]-centers)**2).sum(-1)/4.)
    X=basis(z)
    weights=[]
    for sign in (1,-1):
        ix=z[:,2]*sign>0
        A=X[ix];target=r[ix]
        weights.append(torch.linalg.solve(A.T@A+30*torch.eye(A.shape[1],device=X.device),A.T@target))
    w=torch.stack(weights,1)
    def forward(x):
        y=basis(x)@w
        return torch.where(x[...,2:3]>0,y[...,:1],y[...,1:])
    return forward
def fit():
    src=inspect.getsource(raw6.learn)
    src=src[:src.index('    gram=')]+"""    keep=embed(g,x)
    x=x*keep;y=y*keep
    valid=x.any(1)
    u=u[valid];a=a[valid];r=r[valid];x=x[valid];y=y[valid]
"""+src[src.index('    d=project'):]
    src=src.replace('[:,1]>1','[:,1]>=1.9').replace('v[:,1].clamp(-.3,.3).mean()','v[:,1].clamp(-.3,.3).mean()')
    src=src[:src.index('    predictor=')]+"""    delta[:,0]-=delta[support,0].median()
    predictor=predict(z,r)
"""+src[src.index('    for span'):]
    src=src.replace('range(1,3001)','range(1,2401)').replace("f'{span}.pt'","f'k{span}.pt'")
    ns=dict(globals());exec(src,ns);ns['learn']()
if __name__=='__main__':fit()
