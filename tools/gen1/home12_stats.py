from assay import np,json,dst
rng=np.random.default_rng(6996)
def ci(v):
    return [float(v.mean()),*np.percentile(v[idx].mean(1),[2.5,97.5]).tolist()]
def ratio(a,b):
    def boot(x):return x[:,0][idx].sum(1)/x[:,1][idx].sum(1)
    return [float(x[:,0].sum()/x[:,1].sum()) for x in (a,b)]+np.percentile(boot(a)-boot(b),[2.5,97.5]).tolist()
def read(tag,law,stable=0):
    x=np.load(dst/f'home12_{tag}_{law}_{stable}.npz')['log'].astype(float)
    q,s,al,h,f,b=x.transpose(4,0,1,2,3)
    first=(h.cumsum(-1)==1)&(h>0)
    need=(first&(f==0)).any(-1)
    return dict(T=96-(f.cumsum(-1)>0).sum(-1),hit=f.max(-1),harm=(b*(h.cumsum(-1)>1)*(f.cumsum(-1)==0)).sum(-1),
                contact=h.max(-1),need=need.astype(float),retry=need*f.max(-1),alive=s[...,-1],whole=q.mean(-1))
def late(x):return x[-3:].mean(0)
def early(x):return x[:3].mean(0)
def compare(tag,base,law):
    a,b=read(tag,law),read(base,law)
    z=read(tag,law,1)
    t=a['T']
    s=dict(speed=ci(early(t[:,0])-late(t[:,0])),
           memory=ci(late(t[:,1 if tag.endswith('bare') else 2]-t[:,0 if tag.endswith('bare') else 1])),
           stable=ci(late(z['T'][:,0]-t[:,0])),
           late_time=ci(late(b['T'][:,0]-t[:,0])),
           early_diff=ci(early(a['hit'][:,0]-b['hit'][:,0])),
           late_diff=ci(late(a['hit'][:,0]-b['hit'][:,0])))
    print(tag,base,law,json.dumps({k:np.round(v,4).tolist() for k,v in s.items()}))
    for name,x in [('test',a),('reference',b)]:
        s[name]={k:v.mean(2).tolist() for k,v in x.items()}
        for fn in (early,late):
            v={k:fn(y).mean(1) for k,y in x.items()}
            print(name,fn.__name__,v['T'][0],v['hit'].round(4),v['harm'][0]/v['contact'][0],v['retry'][0]/v['need'][0])
    return s
def summaries():
    global idx
    idx=rng.integers(2048,size=(4000,2048))
    out={}
    for name,tags in [('short',['trainedbare','basebare']),('home',['trained','base']),('refit',['trainedrefit','base'])]:
        key=name
        if name=='refit':name='home'
        if not (dst/f'home12_{tags[0]}_{name}.npz').exists():continue
        a,b=[np.load(dst/f'home12_{t}_{name}.npz')['a'].astype(float) for t in tags]
        d=dict(means=[x.mean(0).tolist() for x in [a,b]],survival=ci(a[:,-1]-b[:,-1]))
        if name=='short':
            for k in (1,2):d[str(k)]=ratio(a[:,[k,0]],b[:,[k,0]])
        else:d['reach']=ratio(a,b)
        print(name,d);out[key]=d
    idx=rng.integers(256,size=(4000,256))
    for tag,base in [('trainedbare','basebare'),('trainedbare','base'),('trained','base'),('trainedrefit','base')]:
        for law in ('color','order'):
            if (dst/f'home12_{tag}_{law}_1.npz').exists() and (dst/f'home12_{tag}_{law}_0.npz').exists():
                out[f'{tag}_{base}_{law}']=compare(tag,base,law)
    (dst/'home12_stats.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':summaries()
