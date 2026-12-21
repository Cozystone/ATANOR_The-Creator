from resume601 import *
from syn19_eval import room
import sys
origin=cache/'home12'/'300.pt'
def start():
    net,opt,g=load(origin)
    state=torch.load(dst/'home12.pt',weights_only=True,map_location=M.DEV)
    assert all(torch.equal(state[k],v) for k,v in net.state_dict().items())
    return net,opt,g
def block(state,tag,phase,law):
    net,opt,g=state
    out=[]
    for k in range(21):
        if k%5==0:
            net.eval()
            w=room(256,22301000+phase,law)
            try:M.roll(net,w)
            finally:w.pool.shutdown()
            out.append(w.alive.cpu().numpy())
            print(tag,phase,law,k,out[-1].mean(),flush=True)
        if k==20:break
        w=room(128,22302000+phase*100+k,law)
        try:
            net.train()
            batch=M.live(net,w,g,sample=0.)
        finally:w.pool.shutdown()
        M.grow_step(net,opt,batch)
    np.savez_compressed(dst/f'key22d_{tag}{phase}.npz',rows=np.stack(out))
    save(cache/f'key22d_{tag}{phase}.pt',20,net,opt,g)
if __name__=='__main__':
    tag=sys.argv[1]
    laws=['color','place','time','color']
    if tag=='seq':
        st=start()
        for i,law in enumerate(laws):block(st,tag,i,law)
    if tag=='fresh':
        for i in [1,2,3]:block(start(),tag,i,laws[i])
    if tag=='single':
        st=load(cache/'key22d_seq0.pt')
        for i in [1,2]:
            block(st,tag,i,'color')
        block(st,tag,3,'color')
    if tag=='probe':block(load(cache/'key22d_single1.pt'),tag,2,'time')
