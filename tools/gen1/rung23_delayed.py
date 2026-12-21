from rung23_eval import *
@torch.no_grad()
def test():
    data=torch.load(cache/'rung23_b2.pt',weights_only=True,map_location=M.DEV)
    x=torch.cat([d[0] for d in data])[:2048]
    for law in ('color','mirror'):
        for seed in (2,3):
            rows=[]
            for mode in ('on','empty','other'):
                class Night(bind(seed,mode)):
                    def act(s,x):
                        if s.tick==34:s.night()
                        return super().act(x)
                q,s,a,y=scene_log(Night,x,data[0][1],law)
                rows.append(torch.stack([s.abs().sum((1,2))>0,a,(a==4)==y.bool()],1).reshape(4,-1,3))
            z=torch.stack(rows,2).cpu().numpy()
            print(law,seed,z[:,:,:,2].mean((0,1)),(z[:,:,0,1]!=z[:,:,1,1]).mean(),flush=True)
            np.savez_compressed(dst/f'rung23_delayed{seed}_{law}.npz',rows=z)
if __name__=='__main__':test()
