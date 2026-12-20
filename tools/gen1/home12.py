from resume601 import *
from due_order import events
from rear2 import life
from joint4 import Synapses
folder=cache/'home12'
folder.mkdir(exist_ok=True)

class Switch(W.World):
    def __init__(s,n,seed,peer='none'):
        super().__init__(n,seed=seed,peer=peer)
        rng=np.random.default_rng(seed+4321)
        s.cut=rng.integers(64,129,n)
        s.new=torch.tensor(rng.integers(1,3,n),device=M.DEV)
        s.mask=torch.as_tensor(s.cut,device=M.DEV)
        s.effects=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)
        s.nextrole=(s.role+s.new[:,None])%3
        s.nextfood=s.nextrole.argmin(1).cpu().numpy()
    def step(s,a):
        if 64<=s.t<=128:
            hit=s.mask==s.t
            s.role=torch.where(hit[:,None],s.nextrole,s.role)
            s.val=s.effects[s.role]
            s.food=np.where(s.cut==s.t,s.nextfood,s.food)
        return super().step(a)

def measure12(net,n,seed):
    net.eval()
    w=Switch(n,seed)
    history=[]
    M.roll(net,w,beat=lambda b:history.append(torch.stack([b.al,w.meals],1)))
    w.pool.shutdown()
    z=torch.stack(history,1).cpu().numpy()
    i=np.arange(n);t=w.cut
    alive=z[i,t,0]>0
    before=z[i,t-1,1]
    again=z[i,t+95,1]>before
    total=z[:,-1,1]>before
    home=rs.measure(net,seed+1,n)[0]
    return dict(home=home['alive'],alive=int(alive.sum()),again96=int(again.sum()),again=int(total.sum()),rate=float(total.sum()/max(1,alive.sum())))

import resume601 as rs
def train():
    verify()
    net,opt,g=load(dst/'resume601_origin.pt')
    assert opt.param_groups[0]['lr']==.001
    assert int(opt.state[net.cell.weight_hh]['step'])==300
    start=time.monotonic()
    log=[]
    for k in range(301):
        if k:
            w=Switch(128,100003+600+k)
            net.train()
            batch=M.live(net,w,g,sample=0.)
            w.pool.shutdown()
            assert torch.equal(w.role,w.nextrole)
            loss=M.grow_step(net,opt,batch)
            del batch
            if k%5==0 or k==1:print(k,round(time.monotonic()-start,1),loss,flush=True)
        if k%50==0:
            save(folder/f'{k}.pt',600+k,net,opt,g)
            row=measure12(net,128,10200000)
            row['k']=k
            log.append(row)
            print(row,flush=True)
            (dst/'home12_progress.json').write_text(json.dumps(log,indent=2))
    torch.save(net.state_dict(),dst/'home12.pt')
if __name__=='__main__':train()
