from rung23_slots import *
from rung23_diag import feat,fit,predict
class Overnight(Slots):
    def act(s,x):
        if s.tick==34:s.night()
        return super().act(x)
@torch.no_grad()
def test():
    data=[key22b.scenes(23018000+i) for i in range(18)]
    torch.save(data,cache/'rung23_b.pt')
    for law in ['color','mirror']:
        q,s,a,y=[torch.cat(t) for t in zip(*(scene_log(Overnight,*d,law) for d in data))]
        k=sum(len(d[0])*4 for d in data[:9])
        x=feat(q,s)
        truth=y[k:].bool()
        out=[truth,s[k:].abs().sum((1,2))>0,predict(x[k:],fit(x[:k],y[:k]))>0,a[k:]==4]
        print(law,len(truth)//4,float(out[1].float().mean()),[float((p==truth).float().mean()) for p in out[2:]],flush=True)
        np.savez_compressed(dst/f'rung23_night_{law}.npz',rows=torch.stack(out,1).cpu().numpy())
if __name__=='__main__':test()
