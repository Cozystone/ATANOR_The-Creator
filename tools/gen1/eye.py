"""Enumerate real two-move sensorimotor branches outside frozen animal."""
from assay import World, M, torch, np, verify, dst
import mujoco
def table(angle=1.25):
    w=World(162,82101)
    w.t=32
    a,b,y=torch.tensor(np.indices((9,9,2)).reshape(3,-1),device=M.DEV)
    w.q[:,:5]=[3.5,3.5,0,0,0]
    for d in w.d:
        d.qpos[:5]=w.q[0,:5]
        mujoco.mj_forward(w.m,d)
    for i,j in enumerate([angle,-angle,np.pi]):
        w.boxn[:,i]=3.5+1.2*np.array([np.cos(j),np.sin(j)])
    for d in w.d:
        d.mocap_pos[:3,:2]=w.boxn[0]
        mujoco.mj_forward(w.m,d)
    w._sync()
    w.col[:]=torch.tensor([[1.,.1,.1],[.1,.1,1.],[.1,1.,.1]],device=M.DEV)
    w.role=torch.stack([2*y,2-2*y,y*0+1],1)
    w.val=torch.tensor([.30,0.,-.10],device=M.DEV)[w.role]
    w.col[y==1]=w.col[y==1][:,[1,0,2]]
    def pic():
        return torch.nn.functional.avg_pool2d(w.picture(),4).flatten(1).cpu().numpy().reshape(9,9,2,-1)
    birth=pic()
    for _ in range(6):w.step(a)
    view=pic()
    motion=torch.stack([w.yaw,w.nyaw],1).cpu().numpy().reshape(9,9,2,2)[:,0,0]
    for _ in range(6):w.step(b)
    w.step(torch.full_like(a,4))
    w.pool.shutdown()
    reward=(.3*w.meals-.1*w.harms-13*w.drain).cpu().numpy().reshape(9,9,2)
    assert np.array_equal(view,np.repeat(view[:,:1],9,1))
    return birth[:,0],view[:,0],motion,reward
if __name__=='__main__':
    verify()
    for ang in [1.25,1.30,1.20]:
        x,v,m,r=table(ang)
        print(ang,abs(x[:,0]-x[:,1]).max(),abs(v[:,0]-v[:,1]).max(1).round(2),r.mean(2).max(1),r.max(1).mean(1))
        np.savez_compressed(dst/f'eye{int(round(100*ang))}.npz',x=x,v=v,m=m,r=r)
