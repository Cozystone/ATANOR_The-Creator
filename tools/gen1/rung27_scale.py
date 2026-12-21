"""Diagnostics only: rescale residual memory. Check online and training retrieval agree."""
from rung27 import *
import rung26_first as before
@torch.no_grad()
def test():
    env=vars(before).copy()
    exec(inspect.getsource(before.check.__wrapped__).split('    d={}')[0]+'    return a,S,net',env)
    a,S,net=env['check']()
    q=a[:,:16];raw=a[:,16:80].reshape(-1,16,4)
    n=a[:,80:89];z=a[:,89:665].view(-1,64,9)
    w=net.far[2].weight[:,:,None]
    out={}
    for s in (6,7):
        r=base(s,'old',net)
        def cancel(m):return score(n,z+r(q,m),w).argmax(1)!=4
        rest=(a[:,-1]>0)&(n.std(1)>thresh(s))&cancel(raw)&cancel(S)
        cuts=[1.,.01,.0001,0.]
        out[str(s)]=[int((rest&cancel(S*k)).sum()) for k in cuts]
        v,u=torch.load(directory(1,s-6)/'0.pt',weights_only=True,map_location='cpu')
        Q=v[:32,:,128:144].float().to(M.DEV);U=u[:32].to(M.DEV)
        g=parent('home12')[1];slow=Slots(net,32,g).slow
        bank=Four(32,slow,cutoff(s));indices=[[] for _ in range(32)]
        ds=[]
        use=(U[:,:,0]==4)&(U[:,:,2]>0)&(U[:,:,1].abs()>bank.cut)
        for h in range(384):
            ds.append(bank.read(Q[:,h]))
            bank.write(Q[:,h],F.one_hot(U[:,h,0].long(),9)*U[:,h,2,None],U[:,h,1])
        i,t=torch.where(U[:,:,2]>0)
        idx=(use.long().cumsum(1)-use.long())[i,t,None]-torch.arange(1,5,device=M.DEV)
        times=torch.where(use)[1]
        pos=times[(idx+use.sum(1).cumsum(0)[i,None]-use.sum(1)[i,None]).clamp_min(0)] if len(times) else torch.zeros_like(idx)
        k=Q[i[:,None],pos];f=U[i[:,None],pos,1]
        val=slow.slow_rate.sigmoid()*k[:,:,:,None]*slow.wv2(f[:,:,None]).tanh()[:,:,None,:]
        val*=slow.slow_keep.sigmoid().pow((t[:,None]-pos-1).clamp_min(0))[:,:,None,None]
        val[idx<0]=0
        actual=torch.stack(ds,1)[i,t];expected=retrieve(Q[i,t],k,val,idx>=0)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        out['agreement'+str(s)]=[len(t),float((actual-expected).abs().max())]
    print(out)
    (dst/'rung27_scale.json').write_text(json.dumps(out))
if __name__=='__main__':test()
