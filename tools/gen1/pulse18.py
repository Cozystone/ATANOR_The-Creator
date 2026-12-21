from resume601 import *
from private_core import Batch
from pair10 import change
import copy,sys
torch.set_num_threads(1)
def origin():
    verify()
    net,opt,g=load(cache/'home12/300.pt')
    ref=torch.load(dst/'home12.pt',map_location=M.DEV,weights_only=True)
    assert all(torch.equal(v,ref[k]) for k,v in net.state_dict().items())
    return net,opt,g
def audit():
    net,opt,g=origin()
    w=W.World(32,seed=181001)
    D=M.live(net,w,g,sample=0.)
    w.pool.shutdown()
    j=int(D['AL'].sum(0).argmax())
    y={k:v[:,j:j+1].clone() for k,v in D.items()}
    m=copy.deepcopy(net)
    o=M.optim(m)
    o.load_state_dict(copy.deepcopy(opt.state_dict()))
    m.opt_far.load_state_dict(copy.deepcopy(net.opt_far.state_dict()))
    M.grow_step(net,opt,y)
    M.grow_step(m,o,dict(y,F=-y['F']))
    out={k:float((v-m.state_dict()[k]).abs().max()) for k,v in net.named_parameters()}
    h=torch.zeros(1,128,device=M.DEV)
    states=[]
    for x in y['X'][:-1]:
        h=m.cell(x,h);states.append(h)
    a=torch.nn.functional.one_hot(y['A'][-2],9).float()
    p=m.fore(torch.cat([h,a],1),y['X'][-2])
    loss=(p[:,480]-y['X'][-1,:,480]).square().mean()
    grads=torch.autograd.grad(loss,states)
    rms=lambda v:v.double().norm().item()
    lag={k:rms(grads[-1-k])/max(rms(grads[-1]),1e-100) for k in (0,1,8,32,64,96,128,192,288,382)}
    print(out,lag)
    (dst/'pulse18_audit.json').write_text(json.dumps(dict(delta=out,lag=lag,alive=int(y['AL'].sum())),indent=2))
def life(lr,swap,n=128):
    net,opt,g=origin()
    b=Batch([dict(net.named_parameters())]*n)
    w=W.World(n,seed=181200)
    eye=torch.eye(9,device=M.DEV)
    h=torch.zeros(n,128,device=M.DEV);last=h[:,:9];r=h[:,0]
    states={};batch=[];rows=[]
    proto=copy.deepcopy(net).cpu()
    def cpu(o):
        d=copy.deepcopy(o.state_dict())
        for v in d['state'].values():
            for k,x in v.items():v[k]=x.cpu()
        return d
    s1,s2=cpu(opt),cpu(net.opt_far)
    for t in range(768 if swap else 384):
        with torch.no_grad():
            if swap and t and t%96==0:change(w,'color',181800+t)
            x=M.sense9(w.picture(),r,w.store,last,w.body())
            h=b.cell(x,h);p,f=b.pred(h,eye.expand(n,-1,-1))
            a=(p[:,:,480]+f).argmax(1)
            alt=M.logits9(net,h,x).argmax(1)
            al=w.alive.clone();last=eye[a]*al[:,None]
            r=10*w.step(a)[0]
            batch.append((x,a,r,al))
            rows.append(torch.stack([al,w.alive,r>0,(a!=alt)&al,a],1).cpu())
        if not lr or (t+1)%96 or t+1==(768 if swap else 384):continue
        D=dict(zip(['X','A','F','AL'],[torch.stack(v).cpu() for v in zip(*batch)]))
        batch=[]
        for i in np.flatnonzero(w.alive.cpu().numpy()):
            if i not in states:
                m=copy.deepcopy(proto);o=M.optim(m)
                for u,d in [(o,s1),(m.opt_far,s2)]:
                    u.load_state_dict(copy.deepcopy(d))
                    u.param_groups[0]['lr']=lr
                states[i]=m,o
            m,o=states[i]
            M.grow_step(m,o,{k:v[:,i:i+1] for k,v in D.items()})
            for k,v in m.named_parameters():b.p[k][i].copy_(v.detach())
    w.pool.shutdown()
    z=torch.stack(rows).numpy()
    print(lr,swap,z[-1,:,1].sum(),z[:,:,3].sum(),flush=True)
    np.savez_compressed(dst/f'pulse18_{lr}_{swap}.npz',rows=z)
if __name__=='__main__':
    if sys.argv[1]=='audit':audit()
    else:
        for x in sys.argv[1:]:
            for swap in [0,1]:life(float(x),swap)
