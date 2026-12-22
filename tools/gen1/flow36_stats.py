from pair34_stats import *
import sys
def data(t):
    if t=='home': d=dict(e25(t),**probe(t))
    else:d=dict(np.load(root/(('far35' if t[0]=='0' else 'flow36')+f'_eval{t}.npz')))
    if 'alive' not in d:d.update(np.load(root/f'flow36_long{t}.npz'))
    return d

def hist(t):
    f='far35' if t[0]=='0' else 'flow36'
    return json.loads((root/f'{f}_run{t}.json').read_text())

def curves36():
    ts=sorted([p.stem[-2:] for p in root.glob('flow36_run??.json')])+['0'+str(i) for i in range(5)]
    table('line|step|first|2-3|within 3|again|travel|far RMS|survival|vs start 95% pp|alarm|stop|dimension|dead|sat')
    for t in ts:
        for a in hist(t):
            v=lambda k:fmt(a[k]) if k in a else '-'
            row(t,a['step'],*[v(k) for k in ['first','later','three','again']],round(a['travel'],5),round(a.get('far_rms',0),4) if 'far_rms' in a else '-',v('survive'),f"{fmt(a['lo'])},{fmt(a['hi'])}" if 'lo' in a else '-',a.get('alarm','-'),a['stop'],round(a['dim'],2),v('dead'),v('sat'))
    table('arm|step|n|first|2-3|within 3|again|distance|far RMS')
    for m in '0NWF':
        histories=[hist(t) for t in ts if t[0]==m]
        for k in range(31):
            v=[a[k] for a in histories if len(a)>k]
            if v:row(m,k*10,len(v),*[round(np.mean([a[j] for a in v])*(1 if j in ('travel','far_rms') else 100),4) if j in v[0] else '-' for j in ('first','later','three','again','travel','far_rms')])

def late():
    table('line|beat|survival|travel|gains per 100|contacts per 100|negative contacts per 100|mean store')
    for m in ['home','0','N','W','F']:
        tags=[m] if m=='home' else [m+str(i) for i in range(5)]
        try:v=[data(t) for t in tags]
        except FileNotFoundError:continue
        b=np.sum([z['blocks'].sum(0) for z in v],0)
        for k,a in enumerate(b):
            row(m,192*(k+1),fmt([z['alive'][:,k] for z in v]),*np.round(a[2:]/a[1]*[1,100,100,100,1],4))
    table('line|own|far restored|memory removed|cell restored|pre restored')
    for i in range(5):
        t='0'+str(i)
        try:x=[np.load(root/f'flow36_restore{t}_{s}.npz')['alive'][:,-1] for s in ('far','mem32','cell','pre')]
        except FileNotFoundError:continue
        row(t,fmt(data(t)['long']),*map(fmt,x))

def verdict():
    W=np.random.default_rng(36001).multinomial(512,np.full(512,1/512),size=4096)/512
    def features(d,swap=False):
        a=d['swap' if swap else 'own'];g=d['general'];o=d['order'];v=d['donor' if swap else 'seq']
        x=np.column_stack([v[:,:,1].mean(1),v[:,-1,2],a[:,0],a[:,1],a[:,2],a[:,3],o[:,:,1].mean(1),o[:,-1,2],g[:,0],d['long'],d['same'],d['timeswap' if swap else 'time'],g[:,1:3]])
        z=np.vstack([x.mean(0),W@x])
        return np.column_stack([z[:,:12],z[:,12]/z[:,13]])*([100]*5+[1]+[100]*7)
    base=features(data('home'))
    keys='seven|alive|first|2-3|within 3|wait|order|order alive|survival|long|same|time|reach'
    table('arm|'+keys)
    row('home',*np.round(base[0],2))
    vals={}
    for m in '0NWF':
        v=[]
        for i in range(5):
            t=m+str(i);d=data(t)
            a=features(d);v.append(a[0]);vals[t]=a
            assert abs(a[0,3]/100-hist(t)[-1]['later'])<1e-8
            row(t,*np.round(a[0],2))
        row(m+' mean',*np.round(np.mean(v,0),2))
    table('paired difference|'+keys)
    def diff(title,x):
        lo,hi=np.percentile(x[1:],[2.5,97.5],axis=0)
        row(title,*[f'{z:+.2f} [{l:+.2f},{r:+.2f}]' if np.isfinite(z) else '-' for z,l,r in zip(x[0],lo,hi)])
    for t,a in vals.items():
        diff(t+' - home',a-base)
        if t[0]!='0':diff(t+' - baseline',a-vals['0'+t[1]])
        if t[0] in 'WF':diff(t+' - N',a-vals['N'+t[1]])
        if t[0]!='N':
            b=a-features(data(t),True);b[:,6:11]=np.nan;b[:,12]=np.nan
            diff(t+' - donor',b)
if __name__=='__main__':
    for a in sys.argv[1:]:dict(curves=curves36,late=late,verdict=verdict)[a]()
