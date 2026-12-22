from swap39_stats import *
w=np.random.default_rng(3901).multinomial(512,np.ones(512)/512,4096)
def ratio(i,x,y):
    a,b=[np.bincount(np.array(i,int),np.asarray(z,float),minlength=512) for z in [x,y]]
    return np.r_[a.sum()/b.sum(),(w@a)/(w@b)]
def show(x):
    a,b=np.nanpercentile(x[1:],[2.5,97.5])
    return f'{x[0]:.3f} [{a:.3f},{b:.3f}]'
def scores():
    for t,ts,d in groups():
        if t=='learn':continue
        p=pd.concat([traces(s) for s in ts],ignore_index=True)
        print('\n##',t)
        table('delay|unseen lineages x worlds|paired decode unseen %')
        for a,b in [(1,1),(2,4),(5,8),(9,16),(17,24),(25,32),(33,48),(49,96)]:
            v=p[p.frame.between(a,b)&p.invisible].groupby(['tag','world']).correct.mean().dropna().reset_index()
            row(f'{a}-{b}',len(v),show(100*ratio(v.world,v.correct,np.ones(len(v)))))
        p=p[p.action.isin([1,2,3])&np.isfinite(p.dist)].copy()
        p['db']=(p.dist/.5).astype(int);p['lag']=p.frame//8;p['fwd']=(p.action==1).astype(float)
        table('approach|matched beats|far same-other|vs strongest turn gap|forward pp')
        for name,v in [('mixed',p),('color',p[p.law==0]),('neutral',p[p.role==1]),('harm',p[p.role==2])]:
            u=v.groupby(['tag','role','law','lag','db']).same.agg(['sum','size'])
            u['fraction']=u['sum']/u['size']
            r=v.join(u.fraction,on=['tag','role','law','lag','db'])
            wt=np.where(r.same,1-r.fraction,-r.fraction)
            row(name,(wt!=0).sum(),*[show(ratio(r.world,wt*r[k],np.maximum(wt,0))*(100 if k=='fwd' else 1)) for k in ('far','margin','fwd')])
def mute():
    for t,ls in [('home',['home']),('X',['X'+str(i) for i in range(5)])]:
        d=pd.concat([pd.read_csv(root/f'swap39_mute{s}.csv') for s in ls])
        d=d[d.deg>0]
        table(t+' group|blocked|failed ID|other|excluded|repeat %|paired change pp')
        for kind,v in [('mixed',d),('harm',d[d.role==2]),('neutral',d[d.role==1]),('color',d[d.law==0]),('color harm',d[(d.role==2)&(d.law==0)])]:
            for m in ('','all','positive','negative'):
                a=sum((v[k+m]==v.fail).astype(int) for k in ['left','right'])
                b=sum((v[k+m]==v.alt).astype(int) for k in ['left','right'])
                z=100*ratio(v.world,a,a+b)
                if not m:refz=z
                row(kind,m or 'none',a.sum(),b.sum(),2*len(v)-a.sum()-b.sum(),show(z),show(z-refz))
if __name__=='__main__':
    for a in sys.argv[1:]:dict(scores=scores,mute=mute)[a]()
