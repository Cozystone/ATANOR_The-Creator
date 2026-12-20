from assay import dst,json,np
rng=np.random.default_rng(309)
def ci(v):
    if not len(v):return None
    j=rng.integers(len(v),size=(4000,len(v)))
    return np.round([v.mean(),*np.percentile(v[j].mean(1),[2.5,97.5])],6).tolist()
def read(name):
    return np.load(dst/f'mix13_{name}.npz')['rows'].astype(float)
def ordinary():
    a,b=map(read,['mix13_ordinary','home12_ordinary'])
    i=rng.integers(len(a),size=(4000,len(a)))
    def ratio(x):return x[:,0].sum()/x[:,1].sum()
    def boot(x):return x[:,0][i].sum(1)/x[:,1][i].sum(1)
    return dict(reach=[ratio(a),ratio(b)],survival=[a[:,2].mean(),b[:,2].mean()],
        delta_survival=ci(a[:,2]-b[:,2]),delta_reach=np.percentile(boot(a)-boot(b),[2.5,97.5]).tolist())
def early(x):return x[:3].mean(0)
def late(x):return x[-3:].mean(0)
def assay(key):
    def get(tag,stable=0):return read(f'{tag}_{key}_{stable}')
    a,h,v,z=get('mix13'),get('home12'),get('vital'),get('mix13',1)
    for y in [a,h,v,z]:
        assert not np.any(y[:,0,:,1]>y[:,0,:,2])
        assert np.all(y[:,0,:,2]==y[:,-1,:,2])
        if key.endswith('_1'):assert np.all(y[:,0,:,2])
    def report(mask):
        x=a[:,0,mask]
        def compare(y):
            return dict(early_hit=ci(early(x[:,:,1]-y[:,0,mask,1])),late_hit=ci(late(x[:,:,1]-y[:,0,mask,1])),
                        late_speed=ci(late(y[:,0,mask,0]-x[:,:,0])))
        r=dict(n=int(mask.sum()),speed=ci(early(x[:,:,0])-late(x[:,:,0])),
               memory=ci(late(a[:,2,mask,0]-a[:,1,mask,0])),
               hit=ci(late(x[:,:,1])-early(x[:,:,1])),
               stable=ci(late(z[:,0,mask,0]-x[:,:,0])),home12=compare(h),vital=compare(v))
        for tag,q in [('mixed',a),('home',h),('old',v),('fixed',z)]:
            r[tag+'_means']=[stage(q[:,0,mask]).mean(0).tolist() for stage in (early,late)] if mask.any() else []
        return r
    full=np.ones(256,bool)
    s=report(full)
    s['through7']=report(a[-1,0,:,2]>0)
    s['common_through7']=report(np.logical_and.reduce([q[-1,0,:,2]>0 for q in [a,h,v,z]]))
    for name,q in [('mixed',a),('home',h),('old',v),('fixed',z)]:
        s[name+'_switches']=q.mean(2).tolist()
    return s
if __name__=='__main__':
    res=dict(ordinary=ordinary())
    print(res)
    for key in ['color_1','order_1','color_0','order_0']:
        r=assay(key)
        res[key]=r
        print(key,{k:r[k] for k in ['speed','memory','stable','home12','vital']})
        for q in [r,r['through7'],r['common_through7']]:
            print(q['n'],q['speed'],np.array(q['mixed_means']).round(4).tolist() if q['n'] else None)
    (dst/'mix13_stats.json').write_text(json.dumps(res,indent=2))
