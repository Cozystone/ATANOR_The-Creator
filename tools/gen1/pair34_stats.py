"""Archive all runs, not just survivors. % and world-paired intervals."""
import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'docs/gen1'
tags=['home']+[m+str(s) for m in 'ABC' for s in range(5)]
def get(tag):
    return json.loads((root/f'pair34_{tag}.json').read_text())
def probe(t):return np.load(root/f'pair34_probe{t}.npz')
def e25(t):return np.load(root/f'pair34_e25{t}.npz')
def table(s):
    print('\n|'+s+'|');print('|'+('---|'*(s.count('|')+1)))
def row(*v):print('|'+ '|'.join(str(a) for a in v)+'|')
def fmt(x):return f'{100*np.mean(x):.2f}'
def curves():
    table('line|end|lowest|stop|first 50 later mean|last 50 later mean|slope pp per 100|dim start/end|dead % start/end|sat % start/end')
    for t in tags[1:]:
        if not (root/f'pair34_{t}.json').exists():continue
        q=get(t)['history']
        if len(q)<2:continue
        v=[i['later'] for i in q]
        row(t,q[-1]['step'],fmt(min(i['survive'] for i in q)),q[-1]['stop'],fmt(v[1:6]),fmt(v[1:][-5:]),round(np.polyfit(np.arange(len(v)),v,1)[0]*1000,2) if len(v)>=6 else '-',*[f"{q[0][k]*f:.2f}/{q[-1][k]*f:.2f}" for k,f in [('dim',1),('dead',100),('sat',100)]])
    print('\n## Trajectories, % of 128 fixed monitoring worlds successful on second or third')
    ts=[t for t in tags[1:] if (root/f'pair34_{t}.json').exists()]
    table('step|'+'|'.join(ts))
    h=[get(t)['history'] for t in ts]
    for k in range(31):row(k*10,*[fmt(q[k]['later']) if len(q)>k else '-' for q in h])

def audit():
    table('line|alive at change|reachable|contact|reachable but missed|died after change before contact|travel/alive beat|yaw/alive beat|contact/reachable beats')
    for t in ['home','A1','A3','A4','A0','A2']:
        a=probe(t)['own'].mean(0)
        row(t,*map(fmt,a[[4,5,6,9,7]]),round(a[11]/a[10],5),round(a[12]/a[10],5),fmt(a[16]/a[15]))
    for t in ['A1','A3','A4']:
        data=get(t);q=data['history'];d=data['updates']
        print('\n##',t,'exact terminal replay:',q[-1].get('exact'))
        table('step|survival|dimension|dead|saturated')
        for r in q[-2:]:row(r['step'],fmt(r['survive']),round(r['dim'],2),fmt(r['dead']),fmt(r['sat']))
        table('module|previous 50 median step RMS|last 10 median|peak|peak update|peak / previous median|Adam RMS before|after|far Adam before|after')
        for k in d[0]:
            v=np.array([x[k][0] for x in d]);m=np.median(v[-60:-10]);j=len(v)-10+v[-10:].argmax()
            row(k,*[f'{z:.4g}' for z in (m,np.median(v[-10:]),v[j])],j+1,round(v[j]/m,3) if m else '-',*[f'{d[i][k][l]:.5g}' if len(d[i][k])>l and d[i][k][l]!=None else '-' for l in (1,2) for i in (-11,-1)])
        table('step|cell|pre|prex|far|memory')
        for i in range(len(d)-10,len(d)):row(i+1,*[f'{d[i][k][0]:.5g}' for k in ('cell','pre','prex','far','mem32')])

def report():
    table('line|first|second or third|within 3|wait|reset second or third|reset within 3|reset wait')
    for t in ['learn','oracle']+tags:
        a=probe(t)
        v=lambda z:[fmt(z[:,1]),fmt(z[:,2]),round(z[:,3].mean(),2)]
        row(t,fmt(a['own'][:,0]),*v(a['own']),*(v(a['reset']) if 'reset' in a else ['-']*3))
    table('line|seven all|alive|time|same|order all|order alive|reach|survival|long')
    for t in tags:
        d=e25(t);a=d['general'].mean(0)
        sv=lambda z:[fmt(z[:,:,1]),fmt(z[:,-1,2])]
        row(t,*sv(d['seq']),fmt(d['time']),fmt(d['same']),*sv(d['order']),fmt(a[1]/a[2]),fmt(a[0]),fmt(d['long']))
    w=np.random.default_rng(34120).multinomial(512,np.full(512,1/512),size=4096)/512
    def features(t,swap=False):
        d=e25(t);a=probe(t)['swap' if swap else 'own'];v=d['donor' if swap else 'seq'];o=d['order']
        u=probe(t)['reset']
        x=np.column_stack([v[:,:,1].mean(1),v[:,-1,2],a[:,1],a[:,2],a[:,3],d['timeswap' if swap else 'time'],o[:,:,1].mean(1),o[:,-1,2],d['general'][:,0],d['long'],a[:,1]-u[:,1],d['general'][:,1:3]])
        y=np.vstack([x.mean(0),w@x])
        return np.column_stack([y[:,:11],y[:,11]/y[:,12]])
    values={t:features(t) for t in tags}
    table('test|all|alive|later|within3|wait|time|order|order alive|survival|long|later reset effect|reach')
    def compare(k,x):
        lo,hi=np.quantile(x[1:],[.025,.975],axis=0)
        row(k,*[f'{v*f:+.2f} [{a*f:+.2f},{b*f:+.2f}]' if np.isfinite(v) else '-' for f,v,a,b in zip([100]*4+[1]+[100]*7,x[0],lo,hi)])
    for t in tags[1:]:compare(t+' - home',values[t]-values['home'])
    for i in '01234':
        for m,n in ('AB','BC'):compare(m+i+' - '+n+i,values[m+i]-values[n+i])
        a=values['A'+i]-features('A'+i,True)
        a[:,6:]=np.nan
        compare('A'+i+' - donor',a)
if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:dict(curves=curves,audit=audit,report=report)[arg]()

