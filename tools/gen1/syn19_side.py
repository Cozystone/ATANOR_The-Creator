from pulse18 import *
import inspect
src=inspect.getsource(life).replace('181200','192000+j').replace("pulse18_","syn19_side_{j}_")
for j in range(16):
    exec(src,globals())
    for lr in [0.,.000003,.00001,.00003]:
        for sw in (0,1):
            if not (dst/f'syn19_side_{j}_{lr}_{sw}.npz').exists():life(lr,sw)
