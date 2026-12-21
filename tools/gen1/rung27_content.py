"""Paired frozen reader diagnosis. Event-only arm is measurement only."""
from rung27_ladder import replay
from rung27 import *
from rung23_diag import feat,fit,predict
@torch.no_grad()
def compare():
    v=torch.load(cache/'rung24base0.pt',weights_only=True,map_location='cpu')
    t,i=torch.where(v[:,:,-3]>0);x=v[t,i]
    histories=[[] for _ in range(512)]
    repeats=[];past=[];hits=[];net,g=parent('home12')
    slow=Slots(net,512,g).slow.cpu()
    delta=slow.write(torch.zeros(len(x),16,4),x[:,:16],F.one_hot(x[:,-7].long(),9),10*x[:,-1])
    keep=float(slow.slow_keep.sigmoid())
    oracle=torch.zeros_like(delta)
    for j,k in enumerate(i.tolist()):
        h=histories[k];u=[l for l in h if x[l,-2]==x[j,-2]]
        if h:
            l=h[-4:][int(F.cosine_similarity(x[j,:16],x[h[-4:],:16]).argmax())]
            oracle[j]=delta[l]*keep**int(t[j]-t[l]-1)
        if u:
            repeats.append(j);past.append(u[-1])
        h.append(j)
    y=x[past,-1]>0;groups=i[repeats]
    assert (x[repeats,-5]==1).all()
    out={}
    for s in (6,7):
        bank,writes=replay(v,s)
        r=base(s,'old',net)
        n=x[:,80:89].to(M.DEV);z=x[:,89:665].to(M.DEV).view(-1,64,9)
        opened=n.std(1)>threshold(s)
        for label,A in [('mixed',x[:,16:80].view(-1,16,4)),('four',bank[t,i,0]),('marked',oracle)]:
            X=feat(x[repeats,:16],A[repeats]);p=torch.zeros_like(y)
            for f in range(4):
                m=groups%4==f;p[m]=predict(X[m],fit(X[~m],y[~m]))>0
            balanced=.5*(p[y].float().mean()+(~p[~y]).float().mean())
            d=r(x[:,:16].to(M.DEV),A.to(M.DEV))
            cancelled=(score(n,z+d*opened[:,None,None],net.far[2].weight[:,:,None]).argmax(1)!=4).cpu()
            row=dict(probe=float(balanced),cancel=[[int((cancelled&(x[:,-5]==m)&sign).sum()) for sign in (x[:,-1]>0,x[:,-1]<0)] for m in (0,1)],writes=writes if label=='four' else None)
            print(s,label,row,flush=True);out[str(s)+label]=row
    (dst/'rung27_content.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2);compare()
