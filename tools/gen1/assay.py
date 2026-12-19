"""Generation 1 read-only assay. Outcome laws live wholly in the environment."""
from pathlib import Path
import hashlib,json,subprocess,sys,os
root=Path(__file__).resolve().parents[2]
dst=root/'docs/gen1'
sys.path.insert(0,str(root/'tools/motor20'))
import cohort
from motor import Learner
from forks import W,M,World,models,np,torch

def verify():
    def git(*args):return subprocess.check_output(['git',*args],cwd=root).decode().strip()
    frozen=json.loads((root/'docs/motor20/frozen.json').read_text())
    cfg=frozen['identity']
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert key==frozen['candidate_sha256']=='7707eee3d4aa2115f4c1af7a5eee2a97e85ccdf70c4d4fa99ec575eade7dd18f'
    assert git('rev-parse','atanor-gen1^{}')==cfg['commit']
    assert git('rev-parse',cfg['commit']+'^{tree}')==cfg['tree']
    assert not git('diff','--name-only',cfg['commit'],'--','*.py',':!tools/gen1/*',':!tools/motor20/attrition.py',':!tools/motor20/audit.py',':!tools/motor20/identity.py')
    for k,v in cfg.items():
        if k.startswith('AVATAR_'):assert os.getenv(k,'0')==v
    assert W.L==384 and W.DARK==32

class TestRoom(World):
    def __init__(s,n,seed,law,cut):
        super().__init__(n,seed)
        s.law=law
        s.cut=cut
        gen=torch.Generator(device=M.DEV).manual_seed(seed+921)
        s.i=torch.arange(n,device=M.DEV)
        s.side=torch.randint(2,(n,1),device=M.DEV,generator=gen)*2-1
        s.phase=torch.randint(36,(n,),device=M.DEV,generator=gen)
        s.map=torch.rand(n,9,device=M.DEV,generator=gen).argsort(1)%3
        s.previous=torch.zeros_like(s.i)
        s.effects=torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)
    def roles(s):
        if s.law=='place':return (s.box[:,:,0]*s.side).argsort(1).argsort(1)
        if s.law=='time':v=((s.phase+s.t)%36)//12
        if s.law=='order':v=s.map[s.i,s.previous]
        return v[:,None].expand(-1,3)
    def step(s,a):
        if s.t>=s.cut:
            s.role=s.roles()
            s.val=s.effects[s.role]
        result=super().step(a)
        s.previous=a.clone()
        return result
    def informed(s):
        food=s.roles().argmin(1) if s.law=='place' else (s.box-s.pos[:,None]).square().sum(2).argmin(1)
        v=s.box[s.i,food]-s.pos
        e=torch.atan2(v[:,1],v[:,0])-s.yaw
        e=torch.atan2(e.sin(),e.cos())
        _,db,dp=s._rays(s.pos,s.yaw[:,None])
        dist,k=db[:,:,0].min(1)
        can=(dist<=W.REACH)&(dist<dp[:,0])
        if s.law=='place':can=can&(k==food)
        prepare=s.map.argmin(1) if s.law=='order' else torch.zeros_like(food)
        return torch.where(can,torch.where(s.roles()[s.i,k]==0,4,prepare),
                           torch.where(e.abs()<.27,1,torch.where(e>0,2,3)))

@torch.no_grad()
def run(net,law,arm,seed,n):
    fork=arm in ('carry','fresh')
    w=TestRoom(n,seed,law,96 if fork else 0)
    gen=torch.Generator(device=M.DEV).manual_seed(seed+567)
    g=Learner(n,'noflow' if arm=='noflow' else 'learned')
    twin=Learner(n,'learned') if arm=='fresh' else None
    stamps=[]
    def choose(t,lg,x,h):
        if t in (96,128,160,224):stamps.append(torch.stack([w.alive.float(),w.meals,w.harms,w.store],1))
        if arm=='random':return torch.randint(9,(n,),device=M.DEV,generator=gen)
        if arm=='known':return w.informed()
        if arm=='base':return lg.argmax(1)
        active=twin if t>=96 and twin is not None else g
        return active.score(x,lg).argmax(1)
    M.roll(net,w,act=choose)
    w.pool.shutdown()
    stamps.append(torch.stack([w.alive.float(),w.meals,w.harms,w.store],1))
    return torch.stack(stamps,1).cpu().numpy()

if __name__=='__main__':
    verify()
    net=next(models())[2]
    law=sys.argv[1]
    assert law in ('place','time','order')
    for arm in sys.argv[2:]:
        assert arm in ('base','random','known','learned','noflow','carry','fresh')
        seed=6800000+1000*('place','time','order').index(law)+(100 if arm in ('carry','fresh') else 0)
        r=run(net,law,arm,seed,512)
        print(law,arm,r[:,-1].mean(0),flush=True)
        np.savez_compressed(dst/(law+'_'+arm+'.npz'),rows=r,seed=seed)
