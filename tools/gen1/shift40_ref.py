from shift40 import *
import runpy
@torch.no_grad()
def ceiling(t):
    cls=runpy.run_path(str(root/'E21-ceil21_lib.py'))['Ref']
    seed=32921000
    w=room(N,seed,'color')
    c=cls(w,'color',t)
    try:
        sw.play(w,c,96)
        z=[]
        for j in range(7):
            sw.change(w,'color',seed+1000+j)
            y,_=sw.play(w,c,96)
            z.append(y[:,:,4].amax(1))
        print(t,torch.stack(z).mean(),w.alive.float().mean(),flush=True)
        np.savez_compressed(dst/f'shift40_{t}.npz',seq=torch.stack(z).numpy(),alive=w.alive.cpu().numpy())
    finally:w.pool.shutdown()
if __name__=='__main__':
    for t in sys.argv[1:]:ceiling(t)
