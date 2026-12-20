"""Same native training as home12. Only the world schedule changes."""
from home12 import Switch,measure12
from resume601 import *
import inspect
folder=cache/'multi14'
folder.mkdir(exist_ok=True)

class Changing(Switch):
    def __init__(s,n,seed):
        super().__init__(n,seed)
        r=np.random.default_rng(seed+731)
        def draw(a,b):return torch.as_tensor(r.integers(a,b,(n,1)),device=M.DEV)
        s.first=s.mask[:,None]
        s.second=draw(161,209)
        s.third=draw(257,305)
        s.side=2*draw(0,2)-1
        s.phase=draw(0,36)
        s.placefirst=draw(0,2).bool()
    def step(s,a):
        if s.t>=64:
            place=(s.box[:,:,0]*s.side).argsort(1).argsort(1)
            clock=((s.phase+s.t)%36)//12
            mid=torch.where((s.t<s.second)==s.placefirst,place,clock)
            s.role=torch.where(s.t>=s.third,s.nextrole,torch.where(s.t>=s.first,mid,s.role))
            s.val=s.effects[s.role]
        return W.World.step(s,a)

def run():
    verify()
    net,opt,g=load(dst/'resume601_origin.pt')
    assert opt.param_groups[0]['lr']==.001 and int(opt.state[net.cell.weight_hh]['step'])==300
    log=[]
    for k in range(1,301):
        w=Changing(128,100603+k)
        net.train()
        try:batch=M.live(net,w,g,sample=0.)
        finally:w.pool.shutdown()
        assert torch.equal(w.role,w.nextrole)
        loss=M.grow_step(net,opt,batch)
        del batch
        if k%10==0:print(k,loss['foretell'],flush=True)
        if k%50==0:
            save(folder/f'{k}.pt',600+k,net,opt,g)
            row=measure12(net,128,10200000)
            row['k']=k
            log.append(row)
            print(row,flush=True)
            (dst/'multi14_progress.json').write_text(json.dumps(log,indent=2))
    torch.save(net.state_dict(),dst/'multi14.pt')
    import home12_refit as refit
    src=inspect.getsource(refit.run).replace('home12','multi14')
    env=dict(vars(refit),get=lambda _:(net.eval(),None),folder=folder)
    exec(src,env)
    env['run']()
if __name__=='__main__':run()
