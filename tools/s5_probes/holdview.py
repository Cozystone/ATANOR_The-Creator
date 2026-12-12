import sys, math, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_ceilings as S5, tools.s5_conditions as SC
from tools import og3_room as O
# Does its state hold what the view before the last turn showed?
# (1) own foretelling: picture miss for a turn that goes back to the view it just left vs a turn to a view not just seen (and vs copying the present view).
# (2) a straight read-out (ridge, held-out lives): the picture k beats ago from the state now, vs from the present senses alone. Only beats after a turn.
DEV=RC.DEV; A=RC.ACTS; NP=RC.NPIC
def ridge(X, Y, Xt, Yt, lam=1e-2):
    mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xt=(Xt-mu)/sd; ym=Y.mean(0)
    W=torch.linalg.solve(X.T@X+lam*X.shape[0]*torch.eye(X.shape[1],device=X.device,dtype=X.dtype), X.T@(Y-ym))
    return float(1-((Xt@W+ym-Yt)**2).sum()/((Yt-Yt.mean(0))**2).sum())
for core in sys.argv[1:]:
    net=RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT/core,map_location=DEV),strict=False); net.eval()
    for c in ("home","mixed_a"):
        n=1024; RC.set_cond(SC.CONDS[c]); g=torch.Generator(device=DEV).manual_seed(28951); R=RC.make("carry",n,g); RC.place_free(R,g)
        h=torch.zeros(n,128,device=DEV); felt=torch.zeros(n,device=DEV); last=torch.zeros(n,A,device=DEV)
        Xs=[]; Hs=[]; As=[]; AL=[]; Pm=[]
        with torch.no_grad():
            for t in range(RC.L):
                x=net.sense(R.picture(),felt,R.store,last); h=net.cell(x,h); a=net.logits(h,x).argmax(1); al=R.alive.clone()
                Pm.append(net.fore(torch.cat([h,F.one_hot(a,A).float()],1),x)[:,:NP])
                r,_,died=R.step(a)
                if RC.TURN_EXTRA: R.head=(R.head+((a==3).float()-(a==2).float())*al.float()*RC.TURN_EXTRA)%(2*math.pi)
                felt=r*10; last=F.one_hot(a,A).float()*al[:,None]; Xs.append(x); Hs.append(h); As.append(a); AL.append(al)
        X=torch.stack(Xs); H=torch.stack(Hs); Aa=torch.stack(As); AL=torch.stack(AL); Pm=torch.stack(Pm); pic=X[...,:NP]; L=RC.L; S0=RC.SHOW+2
        turn=(Aa==2)|(Aa==3); rev=torch.zeros_like(turn); rev[1:]=((Aa[1:]==2)&(Aa[:-1]==3))|((Aa[1:]==3)&(Aa[:-1]==2))
        ok=AL[1:]&AL[:-1]; ok[:S0]=False; miss=((Pm[:-1]-pic[1:])**2).mean(-1); copy=((pic[:-1]-pic[1:])**2).mean(-1)
        for nm,m in (("turn back to the view just left",rev[:-1]&ok),("turn to another view",turn[:-1]&~rev[:-1]&ok)):
            print(core[5:-3], c, nm, "| own picture miss", round(float(miss[m].mean()),5), "| miss if it copied the present view", round(float(copy[m].mean()),5), "| n", int(m.sum()), flush=True)
        tr=torch.arange(n,device=DEV)<n//2
        for k in (1,2,4):
            m=AL[k:]&turn[k-1:L-1 if k==1 else L-1][:L-k] if False else None
            m=(AL[k:]&turn[:L-k] if k==1 else AL[k:]&turn[k-1:L-1]).clone(); m[:S0]=False   # the last act before now was a turn
            Y=pic[:L-k]; Hn=H[k:].double(); Xn=X[k:].double(); Yd=Y.double()
            mt=m&tr[None]; mv=m&~tr[None]
            # reduce the target to its 24 main directions so the read-out is not swamped
            U,Sg,V=torch.pca_lowrank(Yd[mt]-Yd[mt].mean(0),q=24); yt=(Yd[mt]-Yd[mt].mean(0))@V; yv=(Yd[mv]-Yd[mt].mean(0))@V
            print(core[5:-3], c, f"picture {k} beat(s) ago | read from its state now", round(ridge(Hn[mt],yt,Hn[mv],yv),3), "| from the present senses alone", round(ridge(Xn[mt],yt,Xn[mv],yv),3), "| n", int(mt.sum()), flush=True)
