import sys, math, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_ceilings as S5, tools.s5_conditions as SC
from tools import og3_room as O
# Does it turn back and forth? Of turn beats, how often the previous act was the opposite turn; and net turning / all turning per life.
DEV=RC.DEV; A=RC.ACTS
for core in sys.argv[1:]:
    net=RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT/core,map_location=DEV),strict=False); net.eval()
    for c in ("home","mixed_a"):
        n=2048; RC.set_cond(SC.CONDS[c]); g=torch.Generator(device=DEV).manual_seed(28941); R=RC.make("carry",n,g); RC.place_free(R,g)
        h=torch.zeros(n,128,device=DEV); felt=torch.zeros(n,device=DEV); last=torch.zeros(n,A,device=DEV)
        prev=torch.zeros(n,dtype=torch.long,device=DEV); turns=torch.zeros(n,device=DEV); net_t=torch.zeros(n,device=DEV); rev=torch.zeros(n,device=DEV)
        same=torch.zeros(n,device=DEV); fwd_after_fwd=torch.zeros(n,device=DEV); fwd=torch.zeros(n,device=DEV); beats=torch.zeros(n,device=DEV)
        with torch.no_grad():
            for t in range(RC.L):
                x=net.sense(R.picture(),felt,R.store,last); h=net.cell(x,h); lg=net.logits(h,x); a=lg.argmax(1); al=R.alive.clone()
                if t>=RC.SHOW:
                    alf=al.float(); isl=(a==2); isr=(a==3); tr=(isl|isr)
                    turns+=tr.float()*alf; net_t+=(isr.float()-isl.float())*alf
                    rev+=((isl&(prev==3))|(isr&(prev==2))).float()*alf; same+=((isl&(prev==2))|(isr&(prev==3))).float()*alf
                    fwd+=(a==1).float()*alf; fwd_after_fwd+=((a==1)&(prev==1)).float()*alf; beats+=alf
                r,kind,died=R.step(a)
                if RC.TURN_EXTRA: R.head=(R.head+((a==3).float()-(a==2).float())*al.float()*RC.TURN_EXTRA)%(2*math.pi)
                felt=r*10; last=F.one_hot(a,A).float()*al[:,None]; prev=a
        T=turns.sum()
        print(core[5:-3], c, "turn share", round(float(T/beats.sum()),2), "of turns: reverses the last", round(float(rev.sum()/T),2), "repeats the last", round(float(same.sum()/T),2),
              "| net turning / all turning per life", round(float((net_t.abs()/turns.clamp(min=1)).mean()),2), "| forward runs: fwd after fwd", round(float(fwd_after_fwd.sum()/fwd.sum().clamp(min=1)),2), flush=True)
