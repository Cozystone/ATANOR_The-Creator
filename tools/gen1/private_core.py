"""Direct original grow_step on one trajectory at a time, then parallel private GRUs."""
from assay import M,World,Learner,models,verify,torch,np,dst
import copy
N=128
def collect(net,seed):
    w=World(N,seed)
    w.role.fill_(1)
    w.val.zero_()
    g=Learner(N,'learned')
    X=[];A=[];R=[]
    h=torch.zeros(N,128,device=M.DEV)
    r=h[:,0]
    last=h[:,:9]
    for t in range(160):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        a=g.score(x,M.logits9(net,h,x)).argmax(1)
        X.append(x);A.append(a)
        r=10*w.step(a)[0]
        R.append(r)
        last=torch.nn.functional.one_hot(a,9).float()
    assert w.alive.all() and not w.meals.any() and not w.harms.any()
    w.pool.shutdown()
    return torch.stack(X),torch.stack(A),torch.stack(R)

class Batch:
    def __init__(self,weights):
        self.p={k:torch.stack([v[k] for v in weights]) for k in weights[0]}
    def layer(self,x,name):
        return torch.bmm(x,self.p[name+'.weight'].transpose(1,2))+self.p[name+'.bias'][:,None]
    def cell(self,x,h):
        def part(x,k):
            return (torch.bmm(self.p['cell.weight_'+k],x[:,:,None]).squeeze(2)+self.p['cell.bias_'+k]).chunk(3,1)
        r,z,n=part(x,'ih')
        a,b,c=part(h,'hh')
        return torch.lerp((n+(r+a).sigmoid()*c).tanh(),h,(z+b).sigmoid())
    def pred(self,h,a):
        j=torch.cat([h[:,None].expand(-1,a.size(1),-1),a],2)
        return self.layer(self.layer(j,'pre.0').tanh(),'pre.2'),self.layer(self.layer(j,'far.0').tanh(),'far.2').squeeze(2)
def main():
    verify()
    net=next(models())[2]
    assert net.skp==0 and net.fo==0
    torch.set_num_threads(1)
    with torch.no_grad():X,A,F=collect(net,9810100)
    # Independent native trainer, no gradients or optimizers shared.
    data={'X':X[:128].cpu(),'A':A[:128].cpu(),'F':F[:128].cpu(),'AL':torch.ones(128,N)}
    weights=[]
    for j in range(N):
        model=copy.deepcopy(net).cpu()
        opt=M.optim(model)
        M.grow_step(model,opt,{k:v[:,j:j+1] for k,v in data.items()})
        weights.append({k:v.detach().to(M.DEV) for k,v in model.named_parameters()})
    original=dict(net.named_parameters())
    out={}
    with torch.no_grad():
        for arm,params in [('frozen',[original]*N),('own',weights),('other',weights[1:]+weights[:1])]:
            batch=Batch(params)
            h=torch.zeros(N,128,device=M.DEV)
            errors=[]
            for t in range(159):
                h=batch.cell(X[t],h)
                if t>=128:
                    p,_=batch.pred(h,torch.nn.functional.one_hot(A[t],9).float()[:,None])
                    err=(p[:,0]-X[t+1]).square()
                    errors.append(torch.stack([err[:,:480].mean(1),err[:,491:].mean(1)],1))
            w=World(N,9815100)
            g=Learner(N,'learned')
            h=torch.zeros_like(h);r=h[:,0];last=h[:,:9]
            allacts=torch.eye(9,device=M.DEV)[None].expand(N,-1,-1)
            for t in range(384):
                x=M.sense9(w.picture(),r,w.store,last,w.body())
                h=batch.cell(x,h)
                p,f=batch.pred(h,allacts)
                z=p[:,:,480]+f
                if arm=='frozen' and t==0:torch.testing.assert_close(z,M.logits9(net,net.cell(x,torch.zeros_like(h)),x),atol=1e-4,rtol=1e-4)
                a=g.score(x,z).argmax(1)
                last=torch.nn.functional.one_hot(a,9).float()*w.alive[:,None]
                r=10*w.step(a)[0]
            w.pool.shutdown()
            out[arm]=torch.cat([torch.stack(errors).mean(0),torch.stack([w.alive,w.meals,w.harms],1)],1).cpu().numpy()
            print(arm,out[arm].mean(0),flush=True)
            del batch,w
    np.savez_compressed(dst/'private_core.npz',**out)
if __name__=='__main__':main()
