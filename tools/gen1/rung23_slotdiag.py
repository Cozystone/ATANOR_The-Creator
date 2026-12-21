from rung23_slots import *
from rung23_diag import feat,fit,predict
from syn19_stats import ci
@torch.no_grad()
def btest():
    data=[key22b.scenes(23011000+i) for i in range(16)]
    for law in ['color','mirror']:
        rows=[scene_log(Slots,*d,law) for d in data]
        def group(items):
            q,s,a,y=[torch.cat(t) for t in zip(*items)]
            return [s.flatten(1),q,feat(q,s),(q[:,None]@s).squeeze(1),feat(q,s.roll(1,0))],a,y
        x,_,y=group(rows[:8]);z,a,v=group(rows[8:])
        p=[predict(z[i],fit(x[min(i,2) if i==4 else i],y))>0 for i in range(5)]
        out=torch.stack([v,a==4,*p],1).cpu().numpy()
        print(law,len(v)//4,(out[:,1:]==out[:,:1]).mean(0),flush=True)
        np.savez_compressed(dst/f'rung23_slotdiag_{law}.npz',rows=out)
if __name__=='__main__':btest()
