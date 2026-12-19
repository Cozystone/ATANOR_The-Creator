"""Replay protected childhood with instrumentation on actual memory writes."""
from grow import Life,torch,models,verify,dst,np
@torch.no_grad()
def check():
    verify()
    s=Life(128,9684000,next(models())[2],'original')
    step=s.w.step
    touch=torch.zeros(128,dtype=torch.bool,device=s.h.device)
    stats=torch.zeros(128,5,device=s.h.device)
    def audit(a):
        r,k,d=step(a)
        _,_,_,_,valid,_=s.g.prev
        write=valid&((10*r).abs()>.35)
        stats.add_(torch.stack([k>=0,write,write&(k<0),s.w.store<.15,(r>0)&(k<0)],1))
        return r,k,d
    s.w.step=audit
    data=np.load(dst/'grow9684000_original.npz')
    out={}
    for t in (384,1536,3456):
        got=s.segment(t-s.w.t,True)
        np.testing.assert_allclose(got,data['child'+str(t)],atol=1.e-6)
        out[str(t)]=stats.cpu().numpy().copy()
        print(t,out[str(t)].sum(0),flush=True)
    s.w.pool.shutdown()
    np.savez_compressed(dst/'support_audit.npz',**out)
if __name__=='__main__':check()
