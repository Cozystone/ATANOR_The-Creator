"""Descriptive only. Detect repeated action strings ending in a positive change."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
l=np.concatenate([np.load(root/f'due_{s}_flat.npz')['log'] for s in range(9960600,9960604)])
print(np.unique(l[:,:,1][l[:,:,3]>0],return_counts=True))
for k in [2,4,8,16]:
    repeated=total=0;hits=[]
    for life in l:
        seen=set();n=0
        for t in np.flatnonzero(life[:,3]>0):
            if t<k-1:continue
            key=tuple(life[t+1-k:t+1,1])
            total+=1;n+=key in seen;seen.add(key)
        repeated+=n;hits.append(n)
    print(k,repeated,total,np.count_nonzero(hits))
