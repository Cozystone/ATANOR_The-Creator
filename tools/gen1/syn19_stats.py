from assay import dst,np,json
rng=np.random.default_rng(145)
def read(tag,law):
    return np.load(dst/f'syn19_{tag}_{law}.npz')['rows'].astype(float)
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

def abc(t):
    a,b=read(t,'aba')
    m=a[:,2]>0
    return [int(m.sum()),ci((b-a)[m,0]),ci((a-b)[m,1])]
def side():
    result={}
    for s in [0,1]:
        def data(lr):
            return np.concatenate([read('side',f'{i}_{lr}_{s}')[-1,:,1] for i in range(16)])
        b=data(0.)
        result[s]=[[lr,b.mean(),data(lr).mean(),ci(data(lr)-b)] for lr in [3e-6,1e-5,3e-5]]
    return result
if __name__=='__main__':
    import sys
    if sys.argv[1]=='side':
        r=side()
        print(r)
        (dst/'syn19_side.json').write_text(json.dumps(r))
    else:
        for tag in sys.argv[1:]:
            r=dict(aba=abc(tag),ordinary=ordinary(tag,'home12'))
            if tag not in ['home12','c']:
                if tag!='b':r.update(off=ordinary(tag,tag+'off'),shuffle=ordinary(tag,tag+'shuffle'))
                for law in ['color','order']:
                    for ref in ['home12','c',dict(a='f',d='e',b='c')[tag]]:
                        r[law+ref]=lawtest(law,tag,ref)
            print(tag,r['aba'],r['ordinary'])
            (dst/f'syn19_stats_{tag}.json').write_text(json.dumps(r,indent=2))

