"""Five interventions per identical history, fixed baseline continuation policy."""
from restore import *
def rank(a):
    d=a[:,:,None]-a[:,None,:]
    return (d>0).sum(2)+.5*(d==0).sum(2)-2.5
def center(a):
    return a-a.mean(1,keepdim=True)
@torch.no_grad()
def main():
    nets=list(models())
    rows=[]
    for T in (60,110,160):
        W.L=T+20
        effects=[]
        for a in range(5):
            w=World(64,621000+T)
            xs=[];rs=[];als=[]
            def act(t,lg,x,h):
                return lg.argmax(1) if t!=T else torch.full((64,),a,device=M.DEV)
            def beat(b):
                xs.append(b.x);rs.append(b.felt);als.append(b.al)
            M.roll(nets[0][2],w,act=act,beat=beat)
            w.pool.shutdown()
            if a==0:
                history=torch.stack(xs[:T+1])
                live=als[T]
            assert torch.equal(history,torch.stack(xs[:T+1]))
            effects.append((xs[T+1][:,:480],sum(M.R.FADE**j*rs[T+j] for j in range(20)),rs[T],als[T+1]))
        pic,val,imm,alive=[torch.stack(z,1) for z in zip(*effects)]
        scale=nets[0][2].var()[:480].sqrt()
        actual=center(pic)/scale
        ok=live&alive.all(1)
        va=val.cpu().numpy()
        rv=rank(va)
        frame=dict(t=T,live=live.tolist(),ok=ok.tolist(),value=va.tolist(),immediate=imm.tolist(),pred={})
        for name,sha,net in nets:
            h=torch.zeros(64,128,device=M.DEV)
            for x in history: h=net.cell(x,h)
            ha=torch.cat((h[:,None].expand(-1,5,-1),torch.eye(9,device=M.DEV)[:5].expand(64,-1,-1)),2)
            p=net.fore(ha,x[:,None].expand(-1,5,-1))
            pred=center(p[:,:,:480])/scale
            lg=M.logits9(net,h,x)[:,:5].cpu().numpy()
            rf=rank(lg)
            cor=(rf*rv).sum(1)/np.maximum(1e-12,np.linalg.norm(rf,axis=1)*np.linalg.norm(rv,axis=1))
            power=lambda u:u.square().mean((1,2))
            fields=[power(actual),power(pred),power(pred-actual),power(pred.roll(1,1)-actual),
                    power((p[:,:,:480]-pic)/scale),power((x[:,None,:480]-pic)/scale)]
            q=torch.stack(fields,1).cpu().numpy()
            frame['pred'][name]=dict(pic=q.tolist(),rank=cor.tolist(),value=lg.tolist(),near=p[:,:,M.R.FELT].tolist())
            mask=live.cpu().numpy()&(va.std(1)>1e-4)
            print(T,name,mask.sum(),cor[mask].mean(),q[ok.cpu().numpy()].mean(0),flush=True)
        rows.append(frame)
    record('twins.json',rows)
if __name__=='__main__': main()
