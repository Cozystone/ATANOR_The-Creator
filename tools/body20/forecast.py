"""Additional prequential check on the second sample. No effects on behavior."""
import transfer
from forks import *
from route import Route
from readout import ci
from diagnose import batches

@torch.no_grad()
def test():
    rows=[]
    for s,v,m in batches():
        # Only the last fork supplies membership. Include ongoing original histories before it.
        s=s[:,m]
        org=Route(s.size(1),'route')
        losses=[]
        for t,row in enumerate(s[:-5]):
            lg=row[:,497:506]
            # Invoke only the inherited memory part. Same writes as Route.
            from organ import Organ
            out=Organ.score(org,row[:,:497],lg)
            if t<32:continue
            a=s[t+1,:,482:491].argmax(1)
            truth=s[t+1:t+6,:,480].sum(0)
            b=org.f/org.count
            blind=org.f.sum(1)/org.count.sum(1)
            contact=out-lg-(b-b.mean(1,True)).clamp(-.12,.12)*.45
            forecasts=torch.stack([blind,b[org.i,a],blind+.15*contact[org.i,a],blind+.15*contact[org.i,(a-1)%9]],1)
            losses.append((forecasts-truth[:,None]).square())
        rows.append(torch.stack(losses).mean(0).cpu().numpy())
    r=np.concatenate(rows)
    np.savetxt(dst/'forecast.csv',r,delimiter=',',header='pooled,action,pooledVisual,pooledWrong',fmt='%.10g')
    print(r.mean(0),ci(r[:,0]-r[:,2]),ci(r[:,3]-r[:,2]))
if __name__=='__main__':
    transfer.fresh()
    test()
