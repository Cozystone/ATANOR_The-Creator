from resume601 import *
from syn19_eval import room as basic_room
def room(n,seed,law):
    w=basic_room(n,seed,'place' if law=='radial' else law)
    if law=='radial':
        w.roles=lambda: ((w.box-w.pos[:,None]).square().sum(2)*w.side).argsort(1).argsort(1)
    return w
import sys
rep=int(os.environ.get('KEY22_REP','0'))
assert rep in (0,1)
prefix='key22d2_' if not rep else 'key22d3_'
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
            w=room(256,22401000+rep*10000+phase%3,law)
            try:M.roll(net,w)
            finally:w.pool.shutdown()
            out.append(w.alive.cpu().numpy())
            print(tag,phase,law,k,out[-1].mean(),flush=True)
        if k==20:break
        w=room(128,22402000+rep*10000+phase*100+k,law)
        try:
            net.train()
            batch=M.live(net,w,g,sample=0.)
        finally:w.pool.shutdown()
        M.grow_step(net,opt,batch)
    np.savez_compressed(dst/f'{prefix}{tag}{phase}.npz',rows=np.stack(out))
    save(cache/f'{prefix}{tag}{phase}.pt',20,net,opt,g)
if __name__=='__main__':
    tag=sys.argv[1]
    laws=['place','time','radial','place']
    if tag=='seq':
        st=start()
        for i,law in enumerate(laws):block(st,tag,i,law)
    if tag=='fresh':
        for i in [1,2,3]:block(start(),tag,i,laws[i])
    if tag=='single':
        st=load(cache/f'{prefix}seq0.pt')
        for i in [1,2]:
            block(st,tag,i,'place')
        block(st,tag,3,'place')
    if tag=='probe':block(load(cache/f'{prefix}single1.pt'),tag,2,'radial')


