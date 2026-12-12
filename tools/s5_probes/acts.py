import sys, math, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_ceilings as S5, tools.s5_conditions as SC
from tools import og3_room as O
DEV=RC.DEV; A=RC.ACTS
for core in sys.argv[1:]:
    net=RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT/core,map_location=DEV),strict=False); net.eval()
    for c in ("home","mixed_a"):
        n=2048; RC.set_cond(SC.CONDS[c]); g=torch.Generator(device=DEV).manual_seed(28941); R=RC.make("carry",n,g); RC.place_free(R,g); ar=torch.arange(n,device=DEV)
        h=torch.zeros(n,128,device=DEV); felt=torch.zeros(n,device=DEV); last=torch.zeros(n,A,device=DEV); cnt=torch.zeros(2,A,device=DEV); gap=torch.zeros(2,device=DEV); nb=torch.zeros(2,device=DEV)
        with torch.no_grad():
            for t in range(RC.L):
                x=net.sense(R.picture(),felt,R.store,last); h=net.cell(x,h); lg=net.logits(h,x); a=lg.argmax(1); al=R.alive.clone(); d=S5.due_of(R)
                if t>=RC.SHOW:
                    k,dist=R.cast(R.head[:,None]+O.COLS[None].to(DEV),step=.05,far=float(O.S)*1.5); vis=(k.long()==O.THING0+d[:,None]).any(1)
                    top=lg.topk(2,1).values
                    for i,m in enumerate((al&vis, al&~vis)):
                        cnt[i]+=F.one_hot(a[m],A).float().sum(0); gap[i]+=(top[m,0]-top[m,1]).sum(); nb[i]+=m.sum()
                r,kind,died=R.step(a)
                if RC.TURN_EXTRA: R.head=(R.head+((a==3).float()-(a==2).float())*al.float()*RC.TURN_EXTRA)%(2*math.pi)
                felt=r*10; last=F.one_hot(a,A).float()*al[:,None]
        for i,nm in enumerate(("due thing in view","not in view")):
            print(core[5:-3], c, nm, "share of beats", round(float(nb[i]/nb.sum()),2), "acts stay/fwd/left/right/do", [round(float(v),2) for v in cnt[i]/cnt[i].sum()], "gap best-second", round(float(gap[i]/nb[i]),3), flush=True)
