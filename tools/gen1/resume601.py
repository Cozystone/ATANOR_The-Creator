"""Rebuild the archived u300 -> u600 trajectory, not a candidate policy."""
from assay import M,W,models,verify,torch,os,Path,dst,np,hashlib,json
import time
base=Path(os.environ['CORES'])
cache=base/'creator_replay_601'
def fresh():
    net=next(models())[2]
    opt=M.optim(net)
    g=torch.Generator(device=M.DEV).manual_seed(1)
    torch.manual_seed(1)
    return net,opt,g
def save(file,u,net,opt,g):
    torch.save(dict(u=u,model=net.state_dict(),adam=opt.state_dict(),far=net.opt_far.state_dict(),generator=g.get_state(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),torch_version=str(torch.__version__)),file)
def load(file):
    net,opt,g=fresh()
    d=torch.load(file,weights_only=True,map_location='cpu')
    net.load_state_dict(d['model']);opt.load_state_dict(d['adam']);net.opt_far.load_state_dict(d['far'])
    g.set_state(d['generator']);torch.set_rng_state(d['cpu']);torch.cuda.set_rng_state(d['gpu'])
    return net,opt,g
def measure(net,seed,n):
    net.eval();w=W.World(n,seed=seed);a=[];food=torch.zeros(n,device=M.DEV)
    def beat(b):
        a.append(torch.where(b.al,b.a,-1));food.add_((b.felt>0).float())
    M.roll(net,w,beat=beat);w.pool.shutdown()
    act=torch.stack(a);h=act[act>=0]
    return dict(alive=round(float(w.alive.float().mean()),4),meals=round(float(food.mean()),3),acts=[round(float((h==k).float().mean()),3) for k in range(9)]),w.alive.cpu().numpy()
def grow(u,net,opt,g,historical=False):
    w=W.World(128,seed=100003+u,peer='none');net.train()
    lives=M.live(net,w,g,sample=.5 if historical else 0.)
    w.pool.shutdown()
    return M.grow_step(net,opt,lives)
if __name__=='__main__':
    verify();cache.mkdir(exist_ok=True)
    log={row['update']:row for row in (json.loads(line) for line in (base/'avatar_none_rest12_cont_1.log').read_text().splitlines() if line.startswith('{'))}
    net,opt,g=fresh()
    ref={k:v.clone() for k,v in net.state_dict().items()}
    src=base/'avatar_none_rest12_1_u300.pt'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='0f16fe4bcbd23e01f278b795c24921c84f25eb1c1a106ceba4b08a20fcf45623'
    net.load_state_dict(torch.load(src,weights_only=True,map_location=M.DEV))
    start=time.monotonic()
    for u in range(300,601):
        o=grow(u,net,opt,g,True) if u>300 else {}
        if u%10==0 or u==301:
            print(u,round(time.monotonic()-start,2),o,flush=True)
        if u%50==0:
            row=measure(net,380000,128)[0]
            row.update({k:round(v,4) for k,v in o.items() if isinstance(v,float)})
            print('read',row,flush=True)
            assert all(log[u][k]==v for k,v in row.items()),log[u]
            if u==600:assert all(torch.equal(v,ref[k]) for k,v in net.state_dict().items())
            save(cache/f'u{u}.pt',u,net,opt,g)
