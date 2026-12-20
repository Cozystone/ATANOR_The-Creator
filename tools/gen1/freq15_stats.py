from assay import dst,np,json
rng=np.random.default_rng(145)
def read(tag,law):
    return np.load(dst/f'freq15_{tag}_{law}.npz')['rows'].astype(float)
def ci(d):
    if len(d)<2:return None
    i=rng.integers(len(d),size=(4000,len(d)))
    return np.round([d.mean(),*np.percentile(d[i].mean(1),[2.5,97.5])],6).tolist()
def ordinary(tag,ref):
    a,b=[read(t,'ordinary') for t in [tag,ref]]
    i=rng.integers(len(a),size=(4000,len(a)))
    def reach(x):return x[:,0].sum()/x[:,1].sum()
    def boot(x):return x[:,0][i].sum(1)/x[:,1][i].sum(1)
    return dict(reach=[reach(a),reach(b)],survival=[a[:,2].mean(),b[:,2].mean()],
        diff_survival=ci(a[:,2]-b[:,2]),diff_reach=np.percentile(boot(a)-boot(b),[2.5,97.5]).tolist())
def lawtest(law,tag,ref):
    a,b=[read(t,law) for t in [tag,ref]]
    assert np.array_equal(a[0,0],a[0,1])
    def stage(x):
        return np.stack([x[:3].mean(0),x[-3:].mean(0)])
    def profile(x):
        m=x[-1,:,2]>0
        t=stage(x[:,m])
        return dict(n=int(m.sum()),early_late=t.mean(1).tolist(),speed=ci(t[0,:,0]-t[1,:,0]),
                    rate=ci(t[1,:,1]-t[0,:,1]),all_switches=x.mean(1).tolist())
    result=dict(candidate=profile(a[:,0]),parent=profile(b[:,0]))
    for name,q in [('ref',b[:,0]),('stable',a[:,1]),('memory',a[:,2]),('all',a[:,3])]:
        for group in ['birth','both']:
            m=(a[-1,0,:,2]*q[-1,:,2]>0) if group=='both' else np.ones(len(q[0]),bool)
            d=stage(a[:,0,m]-q[:,m])
            result[name+'_'+group]=dict(n=int(m.sum()),early=ci(d[0,:,1]),late=ci(d[1,:,1]),faster=ci(-d[1,:,0]))
    m=a[-1,0,:,2]>0
    result['memory_over_clear']=ci(stage(a[:,3,m,0]-a[:,2,m,0])[1])
    return result
if __name__=='__main__':
    results={}
    for n,baseline in [(0,'home12'),(1,'home12'),(3,'home12'),(1,'freq15_0'),(3,'freq15_1'),(3,'freq15_0')]:
        tag=f'freq15_{n}'
        key=tag+'-vs-'+baseline
        r=results[key]=dict(ordinary=ordinary(tag,baseline))
        print(key,r['ordinary'])
        for law in ['color','order']:
            q=r[law]=lawtest(law,tag,baseline)
            z=q['candidate']
            print(law,z['n'],np.array(z['early_late'])[:,:2].round(4).tolist(),z['speed'],q['ref_birth']['early'],q['ref_both']['faster'])
    (dst/'freq15_stats.json').write_text(json.dumps(results,indent=2))
