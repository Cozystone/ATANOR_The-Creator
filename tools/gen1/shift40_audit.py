"""Audit only. Reunite the two separate records by exact state and visible footprint."""
from shift40_fit import *
import time
@torch.no_grad()
def audit(t):
    p=folder40/t/'joint4_data.pt'
    u=torch.load(p,map_location='cpu',weights_only=True)
    q=rule.regress(u.cuda(),2).cpu()
    # Sort by two state components. Verify all state, scores, outcome and both retinal descriptors.
    a=u.numpy()
    idx=np.lexsort((a[:,1],a[:,0]))
    l,r=idx[:-1],idx[1:]
    ok=(a[l,0]==a[r,0])&(a[l,1]==a[r,1])&(a[l,145]*a[r,145]<0)
    l,r=l[ok],r[ok]
    ok=(a[l,:139]==a[r,:139]).all(1)&(a[l,140]==a[r,140])&(abs(a[l,139]-a[r,139])<1e-5)
    l,r=l[ok],r[ok]
    b=q.max(1).values>q.min(1).values
    v=b[l]&b[r]
    z=q.argmax(1)
    diff=(z[l]!=z[r])&v
    state=torch.load(folder40/(t+'.pt'),weights_only=True,map_location='cpu')
    rate=torch.nn.functional.softplus(state['rates'][3]).item()*.001
    row=[len(a),int(b.sum()),len(l),int(v.sum()),int(diff.sum()),np.exp(-96*rate),np.exp(-384*rate)]
    print(t,row,flush=True)
    np.savetxt(dst/f'shift40_audit{t}.csv',[row],delimiter=',',header='rows,ranked,paired,paired_ranked,opposed,retain96,retain384')
if __name__=='__main__':
    start=time.monotonic()
    for i in range(5):
        for k in ('fixed','change'):
            t=k+str(i)
            while not (folder40/(t+'.pt')).exists():
                if time.monotonic()-start>3600:raise TimeoutError(t)
                time.sleep(8)
            audit(t)
