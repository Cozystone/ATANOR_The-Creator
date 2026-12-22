"""All proportions over births unless explicitly conditional."""
from flow36_stats import *
import flow36_stats as base
xs=['X'+str(j) for j in range(5)]
def events():
    def hits(t):
        if t in ('F','X'):return np.concatenate([hits(t+str(j)) for j in range(5)])
        return np.load(root/f'cross37_hit{t}.npy')
    for name,filter_ in [('mixed',lambda a:a[:,0]>=0),('color3',lambda a:(a[:,0]==0)&(a[:,1]==0)),('color2',lambda a:(a[:,0]==0)&(a[:,1]==1)),('place',lambda a:a[:,0]==1),('time',lambda a:a[:,0]==2)]:
        print('\n##',name)
        table('agent|n|first|2-3|failed first n|next|different given next|same given next|dead before next|censored|mean gap|median gap|different per failure|same per failure|other reachable before or at next|2-3 per failure|success on second given different|success on second given same')
        for t in ['home','F','learn','oracle','X']+['F'+str(i) for i in range(5)]+xs:
            try:a=hits(t)
            except FileNotFoundError:continue
            a=a[filter_(a)]
            b=a[a[:,4]>0];c=b[b[:,6]>0]
            def pct(z):return fmt(z) if len(z) else '-'
            row(t,len(a),fmt(a[:,3]),fmt(a[:,5]),len(b),pct(b[:,6]),pct(c[:,7]),pct(c[:,8]),pct(b[:,9]),pct(1-b[:,6]-b[:,9]),round(c[:,10].mean(),2) if len(c) else '-',np.median(c[:,10]) if len(c) else '-',*[pct(b[:,j]) for j in [7,8,11,5]],pct(c[c[:,7]>0,13]),pct(c[c[:,8]>0,13]))
def ages():
    table('line|end|live beats|chosen mean|chosen variance|target mean|bias|RMSE|MAE|travel|all means|all variance|forward %|RMSE cut at 1152')
    for t in ['home','mean0']+['0'+str(i) for i in range(5)]:
        def z(t):return np.load(root/f'cross37_age{t}.npy')
        v=np.mean([z('0'+str(j)) for j in range(5)],0) if t=='mean0' else z(t)
        for k,b in enumerate(v.sum(1)):
            _,p,p2,y,se,ae,d,m,s,w,e=b/b[0]
            row(t,384*(k+1),int(b[0]),*np.round([p,p2-p*p,y,p-y,se**.5,ae,d,m,s-m*m,w*100,e**.5],5))
def output():
    def loadx(t):return dict(np.load(root/f'cross37_eval{t}.npz')) if t in xs else data(t)
    def hx(t):return json.loads((root/f'cross37_run{t}.json').read_text()) if t in xs else hist(t)
    table('line|step|first|2-3|within3|again|travel|far RMS|survival|95% delta pp|alarm|stop|dead|sat|dim')
    for t in xs:
        for a in hx(t):row(t,a['step'],*[fmt(a[k]) for k in ['first','later','three','again']],round(a['travel'],5),round(a['far_rms'],4),fmt(a['survive']),f"{fmt(a['lo'])},{fmt(a['hi'])}",a['alarm'],a['stop'],fmt(a['dead']),fmt(a['sat']),round(a['dim'],2))
    table('step|n|first|2-3|within3|again|travel|far RMS')
    for k in range(31):
        z=[hx(t)[k] for t in xs if k<len(hx(t))]
        if z:row(k*10,len(z),*[round(np.mean([r[f] for r in z])*(1 if f in ('travel','far_rms') else 100),4) for f in ('first','later','three','again','travel','far_rms')])
    for t in xs:
        d=loadx(t)
        assert np.array_equal(d['swap'],d['own']) and np.array_equal(d['seq'],d['donor'])
        assert np.isclose(d['own'][:,1].mean(),hx(t)[-1]['later'])
    base.data=loadx;base.hist=hx
    verdict37()
def verdict37():
    base_data,base_hist=globals()['base'].data,globals()['base'].hist
    W=np.random.default_rng(36001).multinomial(512,np.full(512,1/512),size=4096)/512
    def features(d,swap=False):
        a=d['swap' if swap else 'own'];g=d['general'];o=d['order'];v=d['donor' if swap else 'seq']
        x=np.column_stack([v[:,:,1].mean(1),v[:,-1,2],a[:,0],a[:,1],a[:,2],a[:,3],o[:,:,1].mean(1),o[:,-1,2],g[:,0],d['long'],d['same'],d['timeswap' if swap else 'time'],g[:,1:3]])
        z=np.vstack([x.mean(0),W@x])
        return np.column_stack([z[:,:12],z[:,12]/z[:,13]])*([100]*5+[1]+[100]*7)
    base=features(base_data('home'))
    keys='seven|alive|first|2-3|within 3|wait|order|order alive|survival|long|same|time|reach'
    table('arm|'+keys)
    row('home',*np.round(base[0],2))
    vals={}
    for m in '0NFX':
        v=[]
        for i in range(5):
            t=m+str(i);d=base_data(t)
            a=features(d);v.append(a[0]);vals[t]=a
            assert abs(a[0,3]/100-base_hist(t)[-1]['later'])<1e-8
            row(t,*np.round(a[0],2))
        row(m+' mean',*np.round(np.mean(v,0),2))
    table('paired difference|'+keys)
    def diff(title,x):
        lo,hi=np.percentile(x[1:],[2.5,97.5],axis=0)
        row(title,*[f'{z:+.2f} [{l:+.2f},{r:+.2f}]' if np.isfinite(z) else '-' for z,l,r in zip(x[0],lo,hi)])
    for t,a in vals.items():
        diff(t+' - home',a-base)
        if t[0]!='0':diff(t+' - baseline',a-vals['0'+t[1]])
        if t[0] in 'XF':diff(t+' - N',a-vals['N'+t[1]])
        if t[0]=='X':diff(t+' - F',a-vals['F'+t[1]])
        if t[0] not in 'NX':
            b=a-features(base_data(t),True);b[:,6:11]=np.nan;b[:,12]=np.nan
            diff(t+' - donor',b)

if __name__=='__main__':
    for a in sys.argv[1:]:dict(events=events,ages=ages,output=output)[a]()
