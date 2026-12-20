from joint4_check import *
def stats(arms,start=9990200,n=2048):
    ix=np.random.default_rng(511).integers(n,size=(4000,n))
    values={};summary={}
    for arm in arms:
        def get(k):
            return np.concatenate([np.load(cache/f'joint4_{arm}_{s}.npz')[k] for s in range(start,start+n//512)])
        l=get('log');y=get('y')
        i,t,v,r=events(l)
        def counts(mask):
            return [np.bincount(i[mask],a,minlength=n) for a in (r[mask].any(1),None)]
        q=np.column_stack([*counts(t>=0),*counts(v[:,0,2]<.3),y,((l[:,:,2]<.3)&(l[:,:,5]==0)).sum(1),l[:,192:,0].mean(1)])
        def read(z):
            a,b,c,d,e,f,g=z.T
            return np.stack([a/b,c/d,e/n,f/n,g/n],-1)
        values[arm]=read(q[ix].sum(1))
        alive=np.r_[l[:,::96,0].sum(0),y.sum()]
        summary[arm]=dict(total=q.sum(0).tolist(),rates=read(q.sum(0)).tolist(),conditional=(alive[1:]/alive[:-1]).tolist())
        print(arm,summary[arm])
    for x,y in [(arms[-1],arms[-2]),(arms[-1],arms[-3]),(arms[-3],arms[0])]+[(arms[-1],a) for a in arms[1:-3]]:
        ci=np.percentile(values[x]-values[y],[2.5,97.5],axis=0)
        summary[x+'-'+y]=ci.tolist();print(x,y,ci[:,:3])
    (dst/f'joint4_summary{start}.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':stats(['base','off','loop','on'])

