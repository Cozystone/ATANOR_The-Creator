from home12 import measure12
from resume601 import *
import inspect,sys
from pair10 import change
class Seven(W.World):
    def __init__(s,n,seed,peer):
        super().__init__(n,seed=seed,peer=peer)
        s.schedule=seed*10
        s.changed=0
    def step(s,a):
        if s.t and s.t%96==0:
            change(s,'color',s.schedule+s.t//96)
            s.changed+=1
        return super().step(a)
def run(n):
    verify()
    tag='long17_'+str(n)
    folder=cache/tag
    folder.mkdir(exist_ok=True)
    net,opt,g=load(dst/'resume601_origin.pt')
    assert opt.param_groups[0]['lr']==.001 and int(opt.state[net.cell.weight_hh]['step'])==300
    log=[]
    start=0
    for step in reversed(range(50,301,50)):
        if (folder/f"{step}.pt").exists() and (dst/f"{tag}_progress.json").exists():
            log=json.loads((dst/f"{tag}_progress.json").read_text())
            if log[-1]["k"]==step:
                net,opt,g=load(folder/f"{step}.pt")
                start=step
                break
    for k in range(start+1,301):
        w={0:W.World,7:Seven}[n](128,seed=150600+k,peer='none')
        net.train()
        W.L=768
        try:batch=M.live(net,w,g,sample=0.)
        finally:
            W.L=384
            w.pool.shutdown()
        assert batch["A"].shape==(768,128) and w.t==768 and getattr(w,"changed",0)==n
        loss=M.grow_step(net,opt,batch)
        batch_end=w.alive.sum().item()
        del batch
        if k%10==0:print(n,k,loss['foretell'],flush=True)
        if k%50==0:
            save(folder/f'{k}.pt',600+k,net,opt,g)
            row=measure12(net,128,10200000)
            row.update(k=k,last_alive=int(batch_end))
            log.append(row)
            print(n,row,flush=True)
            (dst/f'{tag}_progress.json').write_text(json.dumps(log,indent=2))
    torch.save(net.state_dict(),dst/f'{tag}.pt')
    import home12_refit as refit
    env=dict(vars(refit),get=lambda _:(net.eval(),None),folder=folder)
    exec(inspect.getsource(refit.run).replace('home12',tag),env)
    env['run']()
if __name__=='__main__':run(int(sys.argv[1]))


