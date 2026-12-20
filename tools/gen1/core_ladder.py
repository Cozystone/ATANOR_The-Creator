from private_core import M,World,Learner,models,verify,torch,np,dst,copy,N,Batch,collect
import sys
torch.set_num_threads(1)
@torch.no_grad()
def data(net,neutral,seed=9810100):
    if neutral:X,A,F=collect(net,seed)
    else:
        w=World(N,seed)
        g=Learner(N,'learned')
        h=torch.zeros(N,128,device=M.DEV);r=h[:,0];last=h[:,:9]
        X=[];A=[];F=[];alive=[]
        for t in range(160):
            x=M.sense9(w.picture(),r,w.store,last,w.body())
            h=net.cell(x,h)
            a=g.score(x,M.logits9(net,h,x)).argmax(1)
            X.append(x);A.append(a);alive.append(w.alive.clone())
            r=10*w.step(a)[0];F.append(r)
            last=torch.eye(9,device=M.DEV)[a]

        w.pool.shutdown()
        X,A,F=map(torch.stack,(X,A,F))
    return dict(X=X.cpu(),A=A.cpu(),F=F.cpu(),AL=torch.ones(len(A),N) if neutral else torch.stack(alive).cpu())
def train(net,D,n=1,lr=.001,T=128,warm=None):
    out=[]
    for i in range(0,N,n):
        model=copy.deepcopy(net).cpu()
        opt=M.optim(model,lr)
        if warm:
            for o,st in zip([opt,model.opt_far],warm):
                o.load_state_dict(copy.deepcopy(st))
                o.param_groups[0]['lr']=lr
        M.grow_step(model,opt,{k:v[:T,i:i+n] for k,v in D.items()})
        out.extend([{k:v.detach().to(M.DEV) for k,v in model.named_parameters()}]*n)
    return out
@torch.no_grad()
def test(P,seed=9815100):
    n=len(P);w=World(n,seed);g=Learner(n,'learned');b=Batch(P)
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=M.DEV)
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=b.cell(x,h);p,f=b.pred(h,eye.expand(n,-1,-1))
        a=g.score(x,p[:,:,480]+f).argmax(1)
        last=eye[a]*w.alive[:,None]
        r=10*w.step(a)[0]
    w.pool.shutdown()
    return torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
def main():
    verify(); net=next(models())[2];orig=dict(net.named_parameters())
    result={}
    def check(key,P):
        y=test(P);result[key]=y
        d=y[:,0]-result['fixed'][:,0]
        print(key,y.sum(0),sum(d>0),sum(d<0),flush=True)
        np.savez(dst/('core_'+sys.argv[1]+'.npz'),**result)
    check('fixed',[orig]*N)
    if sys.argv[1]=='mixed':
        w=World(N,100604)
        D={k:v.cpu() for k,v in M.live(net,w,torch.Generator(device=M.DEV).manual_seed(1)).items()}
        w.pool.shutdown()
        for n in [128,64,16,4,1]:check('n'+str(n),train(net,D,n,T=384))
        return
    D=data(net,sys.argv[1]=='neutral')
    P=train(net,D)
    check('own',P)
    for part in ['far','cell','pre']:
        check(part,[{k:v if k.startswith(part) else orig[k] for k,v in row.items()} for row in P])
    for n in (128,64,16,4):check('n'+str(n),train(net,D,n))
    for lr in (.0001,.00001):check(str(lr),train(net,D,lr=lr))
if __name__=='__main__':main()

