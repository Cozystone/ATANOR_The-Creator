from rung23_eval import *
from rung23_stats import report
@torch.no_grad()
def check():
    data=torch.load(cache/'rung23_b4.pt',weights_only=True,map_location=M.DEV)
    x=torch.cat([d[0] for d in data])[:2048]
    for i in (6,7):
        rows=[]
        for mode in ('off','on','other'):
            class NoColor(bind(i,mode)):
                def reset(s):
                    super().reset()
                    s.block=True
                def act(s,x):
                    if s.tick==34:assert not s.val.any()
                    return super().act(x)
            _,_,a,y=scene_log(NoColor,x,data[0][1],'color')
            rows.append(((a==4)==y.bool()).reshape(4,-1))
        z=torch.stack(rows,2).cpu().numpy()
        print(i,z.mean((0,1)),report('B',z[:,:,1:2].mean(0),z[:,:,2:3].mean(0)))
        np.savez_compressed(dst/f'rung23_block{i}.npz',rows=z)
if __name__=='__main__':check()
