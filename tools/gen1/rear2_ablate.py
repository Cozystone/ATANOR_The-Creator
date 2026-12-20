from rear2_check import *
from due_order import events
def contrast():
    net=birth()
    assert identity()==json.loads((dst/'rear2_identity.json').read_text())
    g=identity()['config']['genes'].copy()
    g[4]=g[5]=0
    for seed in range(9981100,9981104):
        l,y=life(net,g,True,seed,512,record=True)
        print(seed,y.sum(),flush=True)
        np.savez_compressed(dst/f'rear2_dev_{seed}_2.npz',log=l,y=y)
def summary():
    ids=np.random.default_rng(511).integers(2048,size=(4000,2048))
    scores=[]
    for m in [0,1,2]:
        def get(k):return np.concatenate([np.load(dst/f'rear2_dev_{s}_{m}.npz')[k] for s in range(9981100,9981104)])
        l=get('log');y=get('y')
        i,t,v,r=events(l)
        def rate(sel):
            a=np.bincount(i[sel],r[sel].any(1),minlength=2048);b=np.bincount(i[sel],minlength=2048)
            print(a.sum(),b.sum(),a.sum()/b.sum())
            return a[ids].sum(1)/b[ids].sum(1)
        total=rate(t>=0);late=rate(t>=192);hungry=rate(v[:,0,2]<.3)
        z=np.column_stack([y,l[:,192:,0].mean(1),((l[:,:,2]<.3)&(l[:,:,5]==0)).sum(1)])
        print(m,z.mean(0),z[:,2].sum())
        scores.append(np.column_stack([total,late,hungry,z[ids].mean(1)]))
    for k in (0,2):
        print('on minus',k,np.percentile(scores[1]-scores[k],[2.5,50,97.5],axis=0))
if __name__=='__main__':
    if sys.argv[1]=='run':contrast()
    else:summary()
