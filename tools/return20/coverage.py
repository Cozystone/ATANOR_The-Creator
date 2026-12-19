"""Match contexts and counts exactly. One target per context. Renderer never feeds fitted probes back."""
from restore import *
@torch.no_grad()
def main():
    model=next(models())[2]
    n=192
    w=World(n,622099)
    W.L=100
    xs=[];hs=[];actions=[]
    M.roll(model,w,beat=lambda b:(xs.append(b.x),hs.append(b.h),actions.append(b.a)))
    w.pool.shutdown()
    # Paired records from identical prefixes. Predict one step following forced actions.
    scale=model.var()[:480].sqrt()
    matrices=[]
    for T in (40,62,84):
        images=[]
        W.L=T+2
        for k in range(5):
            w=World(n,622099)
            def policy(t,lg,x,h):
                if t==T:
                    assert torch.equal(x,xs[t])
                    return torch.full((n,),k,device=M.DEV)
                if t==T+1: images.append(x[:,:480]/scale)
                return lg.argmax(1)
            M.roll(model,w,act=policy)
            w.pool.shutdown()
        lg=M.logits9(model,hs[T],xs[T])[:,:5]
        matrices.append((xs[T][:,:480]/scale,torch.stack(images,1),lg.argmax(1)))
    X,Y,A=[torch.stack(a).double().cpu().numpy() for a in zip(*matrices)]
    # Disjoint 128 train and 64 test worlds, shared over times.
    x=X[:,:128].reshape(-1,480)
    y=Y[:,:128].reshape(-1,5,480)-x[:,None]
    z=X[:,128:].reshape(-1,480)
    truth=Y[:,128:].reshape(-1,5,480)
    truth-=truth.mean(1,keepdims=True)
    def solve(a,form):
        kernel=lambda u,v:u@v.T/480+1
        mask=a[:,None]==a[None,:]
        gram=kernel(x,x)
        b=gram+mask if form=='add' else gram*(1+mask)
        alpha=np.linalg.solve(b+.1*np.eye(len(x)),y[np.arange(len(x)),a])
        cross=kernel(z,x)
        pred=np.stack([(cross+(a==k) if form=='add' else cross*(1+(a==k)))@alpha for k in range(5)],1)
        pred-=pred.mean(1,keepdims=True)
        return ((pred-truth)**2).mean((1,2)).reshape(3,64).mean(0)
    def local(a):
        def neighborhood(u):
            frames=u.reshape(-1,3,10,16)
            pad=np.pad(frames,((0,0),(0,0),(1,1),(1,1)),mode='edge')
            return np.lib.stride_tricks.sliding_window_view(pad,(3,3),axis=(2,3)).reshape(len(u),480,9)
        train,test=neighborhood(x),neighborhood(z)
        def estimate(labels):
            preds=[]
            for k in range(5):
                inp=train[labels==k].reshape(-1,9)
                target=y[np.arange(len(x)),a][labels==k].reshape(-1)
                w=np.linalg.solve(inp.T@inp+len(inp)*.01*np.eye(9),inp.T@target)
                preds.append(test@w)
            pred=np.stack(preds,1)
            pred-=pred.mean(1,keepdims=True)
            return ((pred-truth)**2).mean((1,2)).reshape(3,64).mean(0)
        return estimate(a),estimate(np.random.default_rng(997).permutation(a))
    result={'blind':(truth**2).mean((1,2)).reshape(3,64).mean(0).tolist()}
    for label,a in [('habit',A[:,:128].astype(int).ravel()),('random',np.random.default_rng(8831).permutation(np.arange(len(x))%5))]:
        print(label,np.bincount(a,minlength=5))
        good,bad=local(a)
        result[label+'local']=good.tolist()
        result[label+'permuted']=bad.tolist()
        for f in ('add','interaction'): result[label+f]=solve(a,f).tolist()
    print({k:np.mean(v) for k,v in result.items()})
    record('local.json',result)
if __name__=='__main__': main()
