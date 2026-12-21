from rung23_eval import *
@torch.no_grad()
def compare():
    d=torch.load(cache/'rung23_b4.pt',map_location=M.DEV,weights_only=True)
    x=torch.cat([a for a,_ in d])[:2048]
    rows=[]
    for i in (4,5,6,7):
        _,_,act,y=scene_log(bind(i,'on'),x,d[0][1],'color')
        rows.append(((act==4)==y.bool()).reshape(4,-1))
    z=torch.stack(rows,2).cpu().numpy()
    print(z.mean((0,1)))
    np.savez_compressed(dst/'rung23_stable_matched.npz',rows=z)
if __name__=='__main__':compare()
