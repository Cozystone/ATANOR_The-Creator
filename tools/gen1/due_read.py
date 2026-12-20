from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def ci(x):
    m=x.mean();d=2.2414*x.std(ddof=1)/len(x)**.5
    return np.array([m,m-d,m+d])
res={}
for mode in ('flat','due','reverse'):
    l=np.concatenate([np.load(root/f'due_{s}_{mode}.npz')['log'] for s in range(9960600,9960604)])
    y=np.concatenate([np.load(root/f'due_{s}_{mode}.npz')['y'] for s in range(9960600,9960604)])
    res[mode]=y[:,0].astype(float)
    print(mode,y.sum(0),'hungry',((np.diff(l[:,:,4],axis=1,prepend=0)>0)&(l[:,:,2]<.3)).sum())
    if mode=='flat':orig=l
    else:
        diff=((l[:,:,1]!=orig[:,:,1])&(orig[:,:,0]>0)&(l[:,:,0]>0)).any(1)
        print('changed',diff.sum())
    for k in (4,16):
        window=np.lib.stride_tricks.sliding_window_view
        a=window(l[:,:,1],k,axis=1)
        valid=window(l[:,:,0],k,axis=1).all(2)
        persist=(a==a[:,:,:1]).all(2)&valid
        outcome=window(l[:,:,3]>0,k,axis=1).any(2)
        # Count unique recovery events preceded by a constant motor sequence.
        count=(persist&(l[:,k-1:,3]>0)).sum(1)
        print(mode,k,'persistent windows',persist.sum(),'of',valid.sum(),
              'overlap recovery',(persist&outcome).sum(),'terminal recovery events',count.sum(),
              'lives with >=2',(count>=2).sum())

    active=l[:,:369,0]>0
    for i,k in enumerate((4,16)):
        observed=np.lib.stride_tricks.sliding_window_view(l[:,:,3]>0,k,axis=1)[:,:369].any(2)
        loss=lambda j:(observed-l[:,:369,j+i])**2
        delta=loss(6)-loss(8)
        e=(delta*active).sum(1)/active.sum(1).clip(1)
        print(k,loss(6)[active].mean(),loss(8)[active].mean(),ci(e), 'different',((delta!=0)&active).any(1).sum())
for m in ('flat','reverse'):
    d=res['due']-res[m]
    print(m,ci(d),(d>0).sum(),(d<0).sum())
