"""Use original stable contacts and silent regularizer, with causal K read values."""
from rung30 import *
import rung24_quiet as baseline
@torch.no_grad()
def pack(seed):
    net,g=parent('home12')
    rows=np.load(dst/f"rung{28 if seed==2 else 23}_sign{seed}.npz")['rows']
    events=[];silent=[];cursor=0
    for rnd in (1,3):
        for j in range(4):
            v,u=torch.load(directory(rnd,seed)/f'{j}.pt',weights_only=True,map_location='cpu')
            m=replay(v,u,net,g)
            alive=u[:,:,2]>0;event=u[:,:,1].abs()>.15
            i,h=torch.where(alive&event)
            a=rows[cursor:cursor+len(i)];cursor+=len(i)
            assert np.array_equal(a[:,0],i+512*j+2048*(rnd==3))
            assert np.array_equal(a[:,1],h) and np.array_equal(a[:,5],u[i,h,1]>0)
            valid=torch.from_numpy((a[:,2]>=0)&(a[:,3]==0))
            i=i[valid];h=h[valid]
            x=v[i,h].to(M.DEV).float();x[:,144:208]=m[i,h].to(M.DEV)
            ha=torch.cat([x[:,None,:128].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(len(x),-1,-1)],2)
            near=net.fore(ha,x[:,None,794:].expand(-1,9,-1))[:,:,480]
            events.append(torch.cat([x[:,:784],u[i,h,:2].to(M.DEV),near,torch.ones(len(i),1,device=M.DEV)],1))
            i,h=torch.where(alive&~event)
            p=torch.randperm(len(h),generator=torch.Generator().manual_seed(24231000+100*seed+10*rnd+j))[:16384]
            i=i[p];h=h[p]
            z=v[i,h,:784].float();z[:,144:208]=m[i,h]
            silent.append(z)
    assert cursor==len(rows)
    return torch.cat(events),torch.cat(silent).to(M.DEV)
def train(seed):
    assert min(json.loads((dst/'rung30_capacity.json').read_text()))>.9
    a,b=pack(seed)
    print(seed,len(a),len(b),flush=True)
    src=inspect.getsource(baseline.train).replace('a=stable(seed);b=quiet(seed)','a,b=data').replace('d=r(x[:,128:144],x[:,144:208])','d=modify(r,x[:,128:144],x[:,144:208])').replace('r(y[:,128:144],y[:,144:208])','modify(r,y[:,128:144],y[:,144:208])').replace('rung24_B','rung30_R')
    ns=dict(globals(),data=(a,b));exec(src,ns)
    ns['train'](seed)
def reader30(s):
    r=fresh();r.load_state_dict(torch.load(dst/f'rung30_R{s}.pt',map_location=M.DEV,weights_only=True))
    return r
def actor(tag,b,other=False):
    if tag[0]!='R':return prior.actor(tag,b,other)
    return build(reader30(int(tag[1])),b,other)
def live30(tag,b,t):
    src=inspect.getsource(prior.live).replace('28100000','30100000').replace('rung28_live','rung30_live')
    ns=globals().copy();exec(src,ns);ns['live'](tag,b,t)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t.startswith('fit'):train(int(t[-1]))
        else:live30(t[:-2],int(t[-2]),int(t[-1]))
