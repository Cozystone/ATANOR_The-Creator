"""Frozen endpoint interventions. Preserve recurrent weights and color organ."""
from world32_train import *
@torch.no_grad()
def check_memory(tag):
    net,_,_,code=begin()
    net.load_state_dict(torch.load(dst/f'world32_end{tag}.pt',weights_only=True,map_location=M.DEV))
    net.eval()
    live=np.load(dst/f'world32_eval{tag}.npz')
    own=live['seq']
    net.mem32.weight.zero_()
    w=W.World(512,32921000);c=Agent(net,512,code)
    try:
        sw.play(w,c,96)
        seq=[]
        for j in range(7):
            sw.change(w,'color',32922000+j)
            y,_=sw.play(w,c,96)
            seq.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1))
        off=torch.stack(seq,1).cpu().numpy()
    finally:w.pool.shutdown()
    fresh=measure(tag,32923000,512,Agent(net,512,code))
    np.savez_compressed(dst/f'world32_off{tag}.npz',seq=off,fresh=fresh)
    print(tag,'own minus off', (own-off).mean((0,1)),(own-off)[:,-1,2].mean(),(live['fresh']-fresh)[:,6].mean(),flush=True)
if __name__=='__main__':
    todo=set(range(5))
    while todo:
        for t in sorted(todo):
            f=dst/f'world32_eval{t}.npz'
            if f.exists() and time.time()-f.stat().st_mtime>3:
                if not (dst/f'world32_off{t}.npz').exists():check_memory(t)
                todo.remove(t)
        if todo:time.sleep(15)
