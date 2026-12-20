from assay import np,json,dst
rng=np.random.default_rng(191)
def ci(x):
    return np.round([x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5])],6).tolist()
def read(tag,law,stable=0):
    x=np.load(dst/f'live11_{tag}_{law}_{stable}.npz')['log'].astype(float)
    q,s,al,h,f,b=x.transpose(4,0,1,2,3)
    first=(h.cumsum(-1)==1)&(h>0)
    need=(first&(f==0)).any(-1)
    return dict(T=96-(f.cumsum(-1)>0).sum(-1),hit=f.max(-1),harm=(b*(h.cumsum(-1)>1)*(f.cumsum(-1)==0)).sum(-1),
                contact=h.max(-1),need=need.astype(float),retry=need*f.max(-1),alive=s[...,-1],whole=q.mean(-1))
def late(x):return x[-3:].mean(0)
def early(x):return x[:3].mean(0)
def home():
    a,b=[np.load(dst/f'live11_preserve_{t}.npz')['a'] for t in ['new','base']]
    def boot(z):return z[:,0][idx].sum(1)/z[:,1][idx].sum(1)
    return dict(survival=[a[:,2].mean(),b[:,2].mean()],reach=[x[:,0].sum()/x[:,1].sum() for x in (a,b)],
                survival_diff=ci(a[:,2]-b[:,2]),reach_ci=np.percentile(boot(a)-boot(b),[2.5,97.5]).tolist())
if __name__=='__main__':
    idx=rng.integers(2048,size=(4000,2048))
    out={'home':home()}
    print(out)
    idx=rng.integers(256,size=(4000,256))
    for law in ['color','order']:
        c,p,z=read('new',law),read('base',law),read('new',law,1)
        t=c['T']
        s=dict(speed=ci(early(t[:,0])-late(t[:,0])),trace_clear_vs_all=ci(late(t[:,2]-t[:,1])),
               versus_stable=ci(late(z['T'][:,0]-t[:,0])),versus_parent=ci(late(p['T'][:,0]-t[:,0])),
               post_contact_gain=ci(late(c['hit'][:,0]-c['hit'][:,3])))
        print(law,s)
        for name,a in [('new',c),('base',p)]:
            s[name]={k:x.mean(2).tolist() for k,x in a.items()}
            for fn in (early,late):
                v={k:fn(x).mean(1) for k,x in a.items()}
                print(name,fn.__name__,v['T'][0],v['hit'].round(4),v['harm'][0]/v['contact'][0],v['retry'][0]/v['need'][0])
        out[law]=s
    (dst/'live11_stats.json').write_text(json.dumps(out,indent=2))
