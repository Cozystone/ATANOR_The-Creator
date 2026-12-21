"""Old-law refresh comparator. Branch only from the existing end of place."""
from key22d import *
def mix():
    net,opt,g=load(cache/f'{prefix}seq0.pt')
    result=[]
    for phase,law in [(1,'time'),(2,'radial')]:
        rows=[]
        for k in range(21):
            if k%5==0:
                net.eval()
                w=room(256,22401000+rep*10000+phase,law)
                try:M.roll(net,w)
                finally:w.pool.shutdown()
                rows.append(w.alive.cpu().numpy())
            if k==20:break
            w=room(128,22402000+rep*10000+phase*100+k,'place' if k%5==2 else law)
            try:
                net.train()
                batch=M.live(net,w,g,sample=0.)
            finally:w.pool.shutdown()
            M.grow_step(net,opt,batch)
        result.append(np.stack(rows))
        print(phase,np.mean(result[-1],1),flush=True)
    net.eval()
    w=room(256,22401000+rep*10000,'place')
    try:M.roll(net,w)
    finally:w.pool.shutdown()
    y=w.alive.cpu().numpy()
    print('return',y.mean(),flush=True)
    np.savez_compressed(dst/f'key22_mix{rep}.npz',rows=np.stack(result),back=y)
    save(cache/f'key22_mix{rep}.pt',60,net,opt,g)
if __name__=='__main__':mix()
