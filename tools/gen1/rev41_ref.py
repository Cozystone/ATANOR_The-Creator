"""rev41. Independent diagnostics only. Keep external E26 controls outside the organism."""
from cross37_diag import *
from pathlib import Path
import runpy
SEED=56777000
source=Path('D:/claude-tmp/claude/s/395610002517/scratchpad/op56')
def controls():
    result={}
    for k in ['base','c','LK','L','S','O']:
        res=[]
        for i in range(5):
            f=np.load(source/f'X{i}_{SEED}_{k}.npz')
            z=f['seq']
            assert z.shape==(512,7,5)
            res.append(np.column_stack([z[:,:,1].mean(1),z[:,-1,2],f['fixalive']]))
        result[k]=np.stack(res)
        print(k,result[k].mean((0,1)),flush=True)
    np.savez_compressed(dst/'rev41_refs.npz',**result)
@torch.no_grad()
def simple():
    w=room(512,SEED,'color')
    c=runpy.run_path(str(root/'E21-ceil21_lib.py'))['Ref'](w,'color','learn')
    try:
        sw.play(w,c,96)
        r=[]
        for j in range(7):
            sw.change(w,'color',SEED+1000+j)
            y,_=sw.play(w,c,96)
            r.append(y[:,:,4].amax(1))
        z=torch.stack(r,1).numpy()
        np.savez_compressed(dst/'rev41_simple.npz',food=z,alive=w.alive.cpu().numpy())
        print('simple',z.mean(),w.alive.float().mean().item())
    finally:w.pool.shutdown()
if __name__=='__main__':controls();simple()
