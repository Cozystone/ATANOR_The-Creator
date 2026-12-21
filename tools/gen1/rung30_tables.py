"""World-level paired intervals."""
from rung24_tables import row,header,pct,interval
from rung23_stats import dst,np,json
tags=[m+str(s) for m in 'KR' for s in (6,7,8)]
def load(name):
    a=np.load(dst/f'rung30_{name}.npz')['rows'].astype(float)
    assert len(a)==2048
    return a
def live(tag,b,t):
    return load(f'live{tag}_{b}{t}')
def stats():

    rng=np.random.default_rng(23882)

    cuts=[]
    for _ in range(32):
        i=rng.integers(2048,size=(64,2048))
        cuts.append(np.stack([np.bincount(r,minlength=2048) for r in i]))
    W=np.vstack(cuts)
    return W
def paired(v,r):return dict(delta=v,interval=np.quantile(r,[.025,.975],axis=0))
def main():
    W=stats()
    print('## 2048 worlds per test · percentage and paired differences (pp, 95%)')
    for b in [0,1]:
        print('## Color write blocked',b)
        header('arm','reach','survival','recover','reach gap','survival gap','recover gap','G6')
        for tag in ['home']+tags:
            a=np.column_stack([live(tag,b,t) for t in [0,1]])
            score=lambda v:np.stack([v[...,1]/v[...,2],v[...,0],v[...,3]],-1)
            point=score(a.mean(0));boot=score(W@a/2048)
            if tag=='home':p0,b0=point,boot
            d=paired(point-p0,boot-b0)
            row(tag,*map(pct,point),*[interval(d,i) for i in range(3)],bool((d['interval'][0]>=-.03).all()))
        print()
        header('arm','cue','own','donor','home','vs donor','vs home','vs 50','pass')
        for law in ('color','mirror','place','same','time'):
            home=load(f'bhome_{b}{law}').mean(1)[:,0]
            for tag in tags:
                a=load(f'b{tag}_{b}{law}').mean(1)
                own,donor=a.T
                v=np.column_stack([own-donor,own-home,own-.5])
                d=paired(v.mean(0),W@v/2048)
                row(tag,law,*[pct(y.mean()) for y in (own,donor,home)],*[interval(d,i) for i in range(3)],bool((d['interval'][0]>0).all()))
        print()
        header('arm','repeat','N','read open','trace','connection','score','margin','swap %','home agree %','own benefit pp','occupied %')
        for tag in tags:
            prefix='pquiet' if tag[0]=='P' else 'quiet'
            rows=json.loads((dst/f'rung30_{prefix}{b}{tag[1]}.json').read_text())[tag]
            for j,k in enumerate(rows):
                row(tag,j,k[0],pct(k[1]),*['%.5f'%v for v in k[2:6]],pct(k[6]),pct(1-k[7]),pct(k[8]),pct(k[9]))
        print()
def ladder():
    print('## Slot audit (%)')
    header('tag','blocked','law','absent','closed given retained','hit given retained','open and hit N','correct if hit+open','correct if retained+open','correct if closed')
    for b in (0,1):
        for law in ('color','mirror','place','same','time'):
            for tag in tags:
                d=np.load(dst/f'rung30_b{tag}_{b}{law}.npz')
                a,h,o,y=d['trace'].reshape(-1,4).T
                assert np.array_equal(y,d['rows'][:,:,0].flatten())
                assert not (h&~a).any()
                def mean(x):return pct(x.mean()) if x.size else '-'
                row(tag,b,law,mean(~a),mean(~o[a]),mean(h[a]),(h&o).sum(),mean(y[h&o]),mean(y[a&o]),mean(y[~o]))
    print('## Same-state interventions (%)')
    header('tag','blocked','law','always','never','oracle gate','right slot','right slot oracle gate','hit correct','miss correct')
    for b in (0,1):
        for law in ('color','mirror','place','same','time'):
            for tag in tags:
                d=np.load(dst/f'rung30_b{tag}_{b}{law}.npz')
                on,off,right=d['arms'].reshape(-1,3).T
                a,h,o,y=d['trace'].reshape(-1,4).T
                assert np.array_equal(y,np.where(o,on,off))
                row(tag,b,law,*map(mean,[on,off,on|off,right,right|off,on[h],on[~h]]))
if __name__=='__main__':main();ladder()




