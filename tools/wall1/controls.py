from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tools/return20'))
from restore import *
dest=root/'docs/wall1'
def save(name,a):
    (dest/(name+'.json')).write_text(json.dumps(a,allow_nan=False))
@torch.no_grad()
def lives(mode,agent=None,start=620100):
    net=next(models())[2]
    rows=[]
    for seed in range(start,start+4):
        n=64
        w=World(n,seed)
        g=torch.Generator(device=M.DEV).manual_seed(seed+800)
        idx=torch.arange(n,device=M.DEV)
        food=torch.tensor(w.food,device=M.DEV)
        count=torch.zeros(n,device=M.DEV)
        changed=count.clone()
        policy=agent(net,n,mode) if agent else None
        def choose(t,lg,x,h):
            a=lg.argmax(1)
            if mode=='random': b=torch.randint(9,(n,),generator=g,device=M.DEV)
            elif mode=='known':
                v=w.box[idx,food]-w.pos
                e=torch.atan2(v[:,1],v[:,0])-w.yaw
                e=torch.atan2(e.sin(),e.cos())
                _,db,_=w._rays(w.pos,w.yaw[:,None])
                dist,k=db[:,:,0].min(1)
                b=torch.where((dist<=W.REACH)&(k==food),4,torch.where(e.abs()<.27,1,torch.where(e>0,2,3)))
            elif policy: b=policy(t,lg,x,h)
            else: b=a
            count.add_(w.alive)
            changed.add_(w.alive&(a!=b))
            return b
        M.roll(net,w,act=choose)
        w.pool.shutdown()
        rows.extend(torch.stack([w.alive.float(),count,w.meals,w.harms,changed],1).cpu().tolist())
    print(mode,start,np.mean(rows,0),flush=True)
    save(mode+str(start),rows)
    return np.array(rows)
if __name__=='__main__':
    for k in ['random','known','base']: lives(k)
    from coverage import main
    # Execute committed coverage code on a fresh seed without overwriting earlier results.
    import coverage as cov
    assert Path(cov.__file__).resolve()==root/'tools/return20/coverage.py'
    src=Path(cov.__file__).read_text().replace('622099','623099')
    scope={'__name__':'replica'}
    exec(compile(src,'coverage_replica','exec'),scope)
    scope['record']=lambda _,rows:save('replica',rows)
    scope['main']()
