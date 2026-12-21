"""World-level paired intervals. H7/H8 share identical weights and cutoffs with G."""
from rung24_tables import row,header,pct,interval
from rung23_stats import dst,np,json
tags=[m+str(s) for m in 'FGHJK' for s in (6,7,8)]
def load(name):
    a=np.load(dst/f'rung28_{name}.npz')['rows'].astype(float)
    assert len(a)==2048
    return a
def live(tag,b,t):
    if tag in ('H7','H8'):
        d=json.loads((dst/f'rung28_fit{tag[1]}.json').read_text())
        assert d['F']['cut']==d['H']['cut']
        tag='G'+tag[1]
    return load(f'live{tag}_{b}{t}')
def stats(data):
    diff=data.mean(0)
    rng=np.random.default_rng(23882)
    import collections
    cuts=[]
    for _ in range(32):
        i=rng.integers(2048,size=(64,2048))
        cuts.append(np.stack([np.bincount(r,minlength=2048) for r in i]))
    W=np.vstack(cuts)
    return W
def paired(v,r):return dict(delta=v,interval=np.quantile(r,[.025,.975],axis=0))
def main():
    W=stats(np.zeros((1,1)))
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
        for law in ('color','mirror','place','time'):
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
            rows=json.loads((dst/f'rung28_quiet{b}{tag[1]}.json').read_text())[tag]
            for j,k in enumerate(rows):
                row(tag,j,k[0],pct(k[1]),*['%.5f'%v for v in k[2:6]],pct(k[6]),pct(1-k[7]),pct(k[8]),pct(k[9]))
        print()
if __name__=='__main__':main()

