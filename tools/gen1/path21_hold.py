from path21_recall import *
import sys
swap=int(sys.argv[1])
idx=int(sys.argv[2])
r,d=[(0.,False),(1.,False),(1.,True),(.5,False),(1.,'erase'),(1.,'matched')][idx]
a=np.concatenate([run(212200+j,512,r,d,swap) for j in range(4)])
np.savez_compressed(dst/f'path21_hold{swap}_{idx}.npz',rows=a)
print(swap,idx,a.mean(0))

