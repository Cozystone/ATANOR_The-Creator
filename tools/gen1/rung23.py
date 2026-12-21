from key22_day import *
import key22b,runpy
from pathlib import Path
from key22_eval import load as arm
root=Path(r'D:/ATANOR-experiments/ATANOR_BASIS_eval/research')
def harness(roundno,tag,j):
    seed=23000000+100000*roundno+10*j
    w=room(512,seed,'color')
    if tag in ('learn','oracle'):
        c=runpy.run_path(str(root/'E21-ceil21_lib.py'))['Ref'](w,'color',tag)
    elif tag=='homeerase':
        cls,net,g,o=arm('erase')
        net,g=parent('home12')
        c=cls(net,512,(g,None),'on')
    else:
        cls,net,g,o=arm(tag)
        c=cls(net,512,g,o)
    return w,c,seed
@torch.no_grad()
def seven(r,tag,create=None):
    rows=[]
    for j in range(4):
        w,c,seed=harness(r,tag if create is None else 'home',j)
        if create:c=create(c)
        try:
            play(w,c,96)
            logs=[]
            for k in range(7):
                change(w,'color',seed+100+k)
                y,_=play(w,c,96)
                logs.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1).cpu().numpy())
            rows.append(np.stack(logs))
        finally:w.pool.shutdown()
        print(tag,j,flush=True)
    z=np.concatenate(rows,1)
    np.savez_compressed(dst/f'rung23_{r}_{tag}.npz',rows=z)
    print(tag,(z[:,:,1].sum(1)/z[:,:,0].sum(1)).mean(),z[-1,:,2].mean(),flush=True)
if __name__=='__main__':
    for t in sys.argv[2:]:seven(int(sys.argv[1]),t)
