"""Read-only replay of 11d85d8. Audit channels computed after the decision."""
import cohort
from motor import Learner
from route import Route
from forks import *

@torch.no_grad()
def audit(net,mode,j):
    n=512
    w=World(n,4611300+j)
    ag=Route(n,'route') if mode=='route' else Learner(n,'learned')
    food=torch.tensor(w.food,device=M.DEV)
    cols=W.O.COLS.to(M.DEV)
    rows=torch.arange(40,device=M.DEV)[None,:]+.5-W.O.HOR
    log=[]
    def act(t,lg,x,h):
        base=lg.argmax(1)
        a=base if mode=='base' else ag.score(x,lg).argmax(1)
        # Same ray and projection as picture(), including lid.
        _,d,peer=w._rays(w.eye,w.gaze[:,None]-cols[None])
        z,k=d.min(1)
        front=(k==food[:,None])&z.isfinite()&(z<=peer)
        far=w._dbfar.gather(1,k[:,None])[:,0]*cols.cos()
        zn=(z*cols.cos()).clamp_min(.05)
        shift=(W.O.FY*w.pitch.tan())[:,None]
        lo=-W.O.FY*(w.box_h-W.O.EYE)
        top=torch.minimum(lo/zn,lo/far.clamp_min(.05))
        bottom=W.O.FY*W.O.EYE/zn
        # count samples without materialising full per-pixel mask
        bias=rows[:,0:1]+shift
        pixels=((bottom-bias).floor().clamp(-1,39)-(top-bias).ceil().clamp(0,40)+1).clamp_min(0)
        count=torch.where(front,pixels,0).sum(1)
        _,d,peer=w._rays(w.pos,w.yaw[:,None])
        dist,obj=d[:,:,0].min(1)
        can=(dist<=W.REACH)&(dist<peer[:,0])
        reach=torch.where(can,w.role[torch.arange(n,device=M.DEV),obj],3)
        log.append(torch.stack([w.alive,a,base,count,reach,w.meals,w.harms],1).short())
        return a
    M.roll(net,w,act=act)
    w.pool.shutdown()
    trace=torch.stack(log,1).cpu().numpy()
    ref=np.array(json.loads((cohort.dst/(mode+'_fixed.json')).read_text()))[512*j:512*(j+1)]
    assert np.array_equal(w.alive.cpu().numpy(),ref[:,6])
    assert np.array_equal(w.meals.cpu().numpy(),ref[:,1]+ref[:,7])
    assert np.array_equal(w.harms.cpu().numpy(),ref[:,2]+ref[:,8])
    for role,idx in [(0,1),(2,2)]:
        hits=(trace[:,:,4]==role)&(trace[:,:,1]==4)&(trace[:,:,0]>0)
        assert np.array_equal(hits[:,32:].sum(1),ref[:,idx]+ref[:,idx+6])
    print(mode,j,'exact',flush=True)
    return trace
if __name__=='__main__':
    net=next(models())[2]
    for name in sys.argv[1:]:
        data=np.concatenate([audit(net,name,j) for j in range(4)])
        np.savez_compressed(cohort.dst/(name+'_audit.npz'),trace=data)
