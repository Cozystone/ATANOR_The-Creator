from pathlib import Path
import json,numpy as np
dst=Path(__file__).resolve().parents[2]/'docs/reverse20'
def ci(d):
    rng=np.random.default_rng(992)
    d=np.asarray(d,float)
    means=np.concatenate([rng.choice(d,(200,len(d))).mean(1) for _ in range(25)])
    return np.round([d.mean(),*np.percentile(means,[2.5,97.5])],6).tolist()
def analyze():
    data={p.stem:np.array(json.loads(p.read_text())) for p in dst.glob('*.json')}
    result={}
    for name,a in sorted(data.items()):
        assert a.shape==(2048,11) and np.isfinite(a).all()
        assert not ((a[:,0]==0)&(a[:,6]>0)).any()
        success=a[:,7]>0
        known=(a[:,0]>0)&(a[:,1]>0)
        m=dict(survived=int(a[:,6].sum()),alive_mid=int(a[:,0].sum()),found=int(success.sum()),
               censored=float(a[:,3].mean()),post_meals=float(a[:,7].mean()),post_harms=float(a[:,8].mean()),
               previously_fed_alive=int(known.sum()),previously_fed_found=int((known&success).sum()),
               any_alarm=int((a[:,9]>0).sum()),found64=int((a[:,4]>0).sum()))
        print(name,list(m.values()))
        m['survived_and_fed']=int((success*a[:,6]).sum())
        result[name]=m
    for nm in ['base','simple','route','reset','noise','freeplain','freenoise','freereset','sign']:
        if nm+'_fixed' in data and nm+'_flip' in data:
            assert np.array_equal(data[nm+'_flip'][:,:3],data[nm+'_fixed'][:,:3])
    for cond in ['flip','fixed']:
        for new,old in [('reset','route'),('noise','route'),('noise','reset'),('freenoise','freeplain'),('freenoise','base'),('noise','simple'),('reset','sign'),('freereset','freeplain'),('freereset','base')]:
            k=new+'_'+cond
            ref=old+'_'+cond
            if k not in data or ref not in data:continue
            a,b=data[k],data[ref]
            change=a[:,6]-b[:,6]
            both=(a[:,0]==1)&(b[:,0]==1)
            known=both&(a[:,1]>0)&(b[:,1]>0)
            found=(a[:,7]>0).astype(float)-(b[:,7]>0)
            saved=b[:,3]-a[:,3]
            row=dict(survival=ci(change),gained=int((change>0).sum()),lost=int((change<0).sum()),
                     faster=ci(saved),found=ci(found),common=int(both.sum()),common_faster=ci(saved[both]),
                     known=int(known.sum()),known_faster=ci(saved[known]),known_found=ci(found[known]),
                     known_success_counts=[int((x[known,7]>0).sum()) for x in (a,b)])
            row['survived_and_fed']=ci(a[:,6]*(a[:,7]>0)-b[:,6]*(b[:,7]>0))
            result[k+'-vs-'+ref]=row
            print(k,old,row['survival'],row['faster'],row['found'],row['known_faster'])
    (dst/'paired.txt').write_text(json.dumps(result,indent=2))
if __name__=='__main__':analyze()


