"""Online frame registration and fresh closed-loop MuJoCo readout."""
from eye import World,torch,mujoco,M,np,verify,dst
import json
verify()
N=256
i=np.arange(N)
rng=np.random.default_rng(73145)
k=rng.random((N,9)).argsort(1)
q=np.zeros((N,9))
h=np.zeros((N,9,2,9))
g=np.zeros((N,9,2,9,9))
data=np.load(dst/'eye125.npz')
v=data['v']
outcome=np.full((9,9,9,2),-.039)
outcome[:,:,4]=np.round(data['r'].astype(float),5)
registry=[[{} for _ in range(9)] for _ in range(N)]
for t in range(2048):
    z=rng.integers(2,size=N)
    a=q.argmax(1)
    u=k[i,a]
    frames=v[u,z]
    s=[]
    for row,act,frame in zip(registry,a,frames):
        mem=row[act]
        s.append(mem.setdefault(frame.tobytes(),len(mem)))
    s=np.array(s)
    b=h[i,a,s].argmax(1)
    c=g[i,a,s,b].argmax(1)
    d=outcome[u,k[i,b],k[i,c],z]
    g[i,a,s,b,c]+=.5*(d-g[i,a,s,b,c])
    h[i,a,s,b]+=.5*(g[i,a,s,b].max(1)-h[i,a,s,b])
    q[i,a]+=.5*(h[i,a,s].max(1)-q[i,a])
a=q.argmax(1)
u=k[i,a]
def test(ang,mode):
    w=World(N,3435)
    w.t=32
    w.q[:,:5]=[3.5,3.5,0,0,0]
    for j,t in enumerate([ang,-ang,np.pi]):
        w.boxn[:,j]=3.5+1.2*np.array([np.cos(t),np.sin(t)])
    for obj in w.d:
        obj.qpos[:5]=w.q[0,:5]
        obj.mocap_pos[:3,:2]=w.boxn[0]
        mujoco.mj_forward(w.m,obj)
    w._sync()
    w.col[:]=torch.tensor([[1.,.1,.1],[.1,.1,1.],[.1,1.,.1]],device=M.DEV)
    w.role=torch.tensor([0,2,1],device=M.DEV).repeat(N,1)
    w.role[1::2]=w.role[1::2][:,[1,0,2]]
    w.val=torch.tensor([.30,0.,-.10],device=M.DEV)[w.role]
    w.col[1::2]=w.col[1::2][:,[1,0,2]]
    for _ in range(6):w.step(torch.tensor(u,device=M.DEV))
    if mode=='flip':w.col=w.col[:,[1,0,2]]
    frames=torch.nn.functional.avg_pool2d(w.picture(),4).flatten(1).cpu().numpy()
    s=[]
    for row,act,x in zip(registry,a,frames):
        mem=row[act]
        if mode=='nearest':
            s.append(np.argmin([np.square(x-np.frombuffer(y,np.float32)).sum() for y in mem]))
        else:s.append(mem.get(x.tobytes(),-1))
    s=np.array(s)
    b=np.where(s<0,0,h[i,a,s].argmax(1))
    c=np.where(s<0,0,g[i,a,s,b].argmax(1))
    for _ in range(6):w.step(torch.tensor(k[i,b],device=M.DEV))
    w.step(torch.tensor(k[i,c],device=M.DEV))
    w.pool.shutdown()
    return [int((s<0).sum()),int(w.meals.sum()),int(w.harms.sum()),float(w.store.mean()-.5)]
res={str(ang)+mode:test(ang,mode) for ang in (1.25,1.2,1.3) for mode in ('exact','nearest','flip')}
res['neck']=int(np.isin(u,[5,6]).sum())
print(res)
(dst/'live_eye.json').write_text(json.dumps(res,indent=2))
