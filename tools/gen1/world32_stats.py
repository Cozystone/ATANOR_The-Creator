"""Paired diagnostics, resampling worlds within each fixed training lineage."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
n=512
rng=np.random.default_rng(320088)
weights=np.vstack([np.ones(n)/n,rng.multinomial(n,np.full(n,1/n),size=4096)/n])
def metrics(tag):
    d=np.load(root/f'world32_eval{tag}.npz')
    seq=d['seq'].astype(float)
    live,ate,surv=(weights@seq[:,:,k] for k in range(3))
    f=d['fresh'];g=weights@d['general']
    a={'again':(ate/live).mean(1),'all':ate.mean(1),'alive':surv[:,-1],
       'reach':g[:,1]/g[:,2],'survive':g[:,0],'first':weights@d['first'],
       'first3':weights@f[:,6],'wait':weights@f[:,5],'freshAlive':weights@f[:,3]}
    for k in ('color','place','same','time'):
        a[k]=weights@d[k];a[k+'SwapGap']=weights@(d[k]-d[k+'swap'])
    for j,k in enumerate(['color','place','time']):
        b=f[:,0]==j
        a[k+'First3']=(weights@(f[:,6]*b))/(weights@b)
        a[k+'Wait']=(weights@(f[:,5]*b))/(weights@b)
    return a

def report(tags):
    print('# World32 | paired results, 512 worlds per test, 4096 paired resamples')
    print()
    print('|line|last update|lowest survival %|dead % range|saturated % range|stopped|')
    print('|---|---|---|---|---|---|')
    for tag in tags:
        q=json.loads((root/f'world32_train{tag}.json').read_text())
        assert [x['step'] for x in q]==list(range(0,q[-1]['step']+1,10))
        def ran(k):
            v=[x[k]*100 for x in q];return f'{min(v):.2f}–{max(v):.2f}'
        print(f"|{tag}|{q[-1]['step']}|{min(x['survive'] for x in q)*100:.2f}|{ran('dead')}|{ran('sat')}|{q[-1]['stop']}|")
    home=metrics('home')
    for tag in tags:
        print(f'\n## Line {tag}\n')
        print('|test|home12|line|difference [95%]|')
        print('|---|---|---|---|')
        for k,v in metrics(tag).items():
            factor=1 if k.lower().endswith('wait') else 100
            diff=(v-home[k])*factor
            l,h=np.quantile(diff[1:],[.025,.975])
            print(f'|{k}|{home[k][0]*factor:.2f}|{v[0]*factor:.2f}|{diff[0]:+.2f} [{l:+.2f}, {h:+.2f}]|')
if __name__=='__main__':
    import sys
    report(sys.argv[1:] or list(range(5)))
def extra(tags):
    print('\n## Diagnostic differences (percentage points, 95% paired intervals)\n')
    print('|line|endpoint|own|comparison|difference [95%]|')
    print('|---|---|---|---|---|')
    def compare(k,a,b):
        delta=100*(a-b)
        lo,hi=np.quantile(delta[1:],[.025,.975])
        print(f'|{t}|{k}|{100*a[0]:.2f}|{100*b[0]:.2f}|{delta[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]|')
    def extra_metrics(d):
        v=d['seq']
        return [(weights@v[:,:,1]/(weights@v[:,:,0])).mean(1),weights@v[:,-1,2],weights@d['fresh'][:,6]]
    for t in tags:
        own,off=[extra_metrics(np.load(root/f'world32_{k}{t}.npz')) for k in ('eval','off')]
        for k,a,b in zip(['again vs off','alive vs off','first3 vs off'],own,off):compare(k,a,b)
        for j,k in enumerate(['any touch','first try','second or third','hurt first','hurt then ate']):
            a,b=[np.load(root/f'world32_contact{s}.npz')['rows'][:,j] for s in (t,'home')]
            compare(k+' vs home',weights@a,weights@b)
if __name__=='__main__':extra(sys.argv[1:] or list(range(5)))
