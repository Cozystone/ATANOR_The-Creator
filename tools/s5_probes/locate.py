"""Where does a life first fail? Chain per life (room beats, while alive): the due thing was in view -> the body came within
1.5 cells -> it stood facing it within reach -> it touched it. Being vs the all-knowing script, same condition, same seeds."""
import sys, math, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_ceilings as S5, tools.s5_conditions as SC
from tools import og3_room as O
DEV=RC.DEV; A=RC.ACTS; G=O.G
def run(net, cond, n=2048, seed=28931, world="carry"):
    RC.set_cond(cond); g=torch.Generator(device=DEV).manual_seed(seed); R=RC.make(world,n,g); RC.place_free(R,g); ar=torch.arange(n,device=DEV)
    h=torch.zeros(n,128,device=DEV); felt=torch.zeros(n,device=DEV); last=torch.zeros(n,A,device=DEV); st=dict(g=torch.Generator(device=DEV).manual_seed(seed+7))
    seen=torch.zeros(n,dtype=torch.bool,device=DEV); near=seen.clone(); faced=seen.clone(); touched=seen.clone(); wrongfirst=seen.clone(); anyt=seen.clone(); life=torch.zeros(n,device=DEV); fwd=torch.zeros(n,device=DEV); path=torch.zeros(n,device=DEV)
    with torch.no_grad():
        for t in range(RC.L):
            if net is None: a=S5.p_oracle(R,st)
            else:
                x=net.sense(R.picture(),felt,R.store,last); h=net.cell(x,h); a=net.logits(h,x).argmax(1)
            al=R.alive.clone(); d=S5.due_of(R)
            if t>=RC.SHOW:
                k,dist=R.cast(R.head[:,None]+O.COLS[None].to(DEV),step=.05,far=float(O.S)*1.5); seen|=al&(k.long()==O.THING0+d[:,None]).any(1)
                c=R.where[ar,d].float()+.5; near|=al&((c-R.pos).norm(dim=1)<=1.5)
                k0,d0=R.cast(R.head[:,None],step=.02,far=2.0); faced|=al&(k0[:,0].long()==O.THING0+d)&(d0[:,0]<=G.REACH)
            p0=R.pos.clone(); r,kind,died=R.step(a)
            if RC.TURN_EXTRA: R.head=(R.head+((a==3).float()-(a==2).float())*al.float()*RC.TURN_EXTRA)%(2*math.pi)
            tch=(kind>=0)&al; wrongfirst|=tch&(kind!=d)&~anyt; anyt|=tch; touched|=tch&(kind==d); life+=al.float(); fwd+=((a==1)&al).float(); path+=(R.pos-p0).norm(dim=1)
            felt=r*10; last=F.one_hot(a,A).float()*al[:,None]
    f=lambda m: round(float(m.float().mean()),2)
    return dict(seen=f(seen), near=f(near), faced=f(faced), touched=f(touched), first_touch_wrong=f(wrongfirst), beats_alive=round(float(life.mean())), forward=round(float(fwd.mean()),1), path_cells=round(float(path.mean()),1), alive_end=f(R.alive))
print("HELD", RC.HELD)
conds=["home","big_turn","mixed_a","HELD_beyond"]
for c in conds: print("script", c, run(None, SC.CONDS[c]), flush=True)
for core in sys.argv[1:]:
    net=RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT/core,map_location=DEV),strict=False); net.eval()
    for c in conds: print(core[5:-3], c, run(net, SC.CONDS[c]), flush=True)
