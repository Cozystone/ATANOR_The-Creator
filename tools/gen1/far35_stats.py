from pair34_stats import *
def read(t,k):return np.load(root/f'far35_{t}_{k}.npy').astype(float)
def audit35():
    table('prior trial / 128|0|50|100|150|200|250|300|below')
    for t in ['home12','freq15_0','freq15_1','freq15_3']:
        v=[read(t,k).mean() for k in range(0,301,50)]
        row(t,*map(fmt,v),sum(x<v[0]-.08 for x in v))
    table('line|step|previous 128|stop 128|drop vs start pp|previous 512|stop 512|delta vs start pp [95%]|below')
    base=read('H',0)
    for t in ['A1','A3','A4']+tags[6:]:
        a,b=get(t)['history'][-2:]
        k=b['step'];z=read(t,k)
        lo,hi=np.percentile(np.random.default_rng(3535).choice(z-base,(4096,512)).mean(1),[2.5,97.5])*100
        row(t,k,fmt(a['survive']),fmt(b['survive']),fmt(b['survive']-.671875),fmt(read(t,k-10)),fmt(z),f'{fmt(z-base)} [{lo:.2f},{hi:.2f}]',z.mean()<base.mean()-.08)

def results():
    lines=[p.stem[-2:] for p in sorted(root.glob('far35_run??.json'))]
    h={t:json.loads((root/f'far35_run{t}.json').read_text()) for t in lines}
    table('schedule/seed|updates|minimum %|stop|first %|second or third %|within 3 %|distance/live beat|dim|dead %|saturated %')
    for t in lines:
        a=h[t][-1]
        row(t,a['step'],fmt(min(v['survive'] for v in h[t])),a['stop'],*[fmt(a[k]) for k in ('first','later','three')],round(a['travel'],5),round(a['dim'],2),fmt(a['dead']),fmt(a['sat']))
    for j in ['later','travel','survive']:
        print('\n##',j)
        table('updates|'+'|'.join(lines))
        for i in range(max(map(len,h.values()))):
            row(10*i,*[round(h[t][i][j]*(1 if j=='travel' else 100),5 if j=='travel' else 2) if i<len(h[t]) else '-' for t in lines])
    table('line|seven|alive|within 3|wait|same|time|order|order alive|reach|survival|long|donor seven|donor alive|donor within 3|donor wait|donor time')
    for t in ['home']+lines:
        if t=='home':d=dict(e25(t),**probe(t))
        elif (root/f'far35_eval{t}.npz').exists():d=np.load(root/f'far35_eval{t}.npz')
        else:continue
        def seven(z):return [fmt(z[:,:,1]),fmt(z[:,-1,2])]
        def fresh(z):return [fmt(z[:,2]),round(z[:,3].mean(),2)]
        v=d['general'].mean(0)
        row(t,*seven(d['seq']),*fresh(d['own']),fmt(d['same']),fmt(d['time']),*seven(d['order']),fmt(v[1]/v[2]),fmt(v[0]),fmt(d['long']),*([*seven(d['donor']),*fresh(d['swap']),fmt(d['timeswap'])] if t!='home' else ['-']*5))
if __name__=='__main__':
    audit35()
    results()

def summary35():
    W=np.random.default_rng(3512).multinomial(512,np.full(512,1/512),size=4096)/512
    def features(d):
        a=d['own'];g=d['general'];o=d['order'];v=d['seq']
        x=np.column_stack([v[:,:,1].mean(1),v[:,-1,2],a[:,2],a[:,3],o[:,:,1].mean(1),o[:,-1,2],g[:,0],d['long'],g[:,1:3]])
        z=np.vstack([x.mean(0),W@x])
        return np.column_stack([z[:,:8],z[:,8]/z[:,9]])
    base=features(dict(e25('home'),**probe('home')))
    table('line versus home pp [95%]|seven|alive|within 3|wait beats|order|order alive|survival|long|reach')
    for m in '820T':
        stats=[]
        for i in range(5):
            t=m+str(i)
            d=np.load(root/f'far35_eval{t}.npz')
            a=features(d)
            diff=(a-base)*[100,100,100,1,100,100,100,100,100]
            lo,hi=np.percentile(diff[1:],[2.5,97.5],axis=0)
            row(t,*[f'{z:+.2f} [{l:+.2f},{r:+.2f}]' for z,l,r in zip(diff[0],lo,hi)])
            h=json.loads((root/f'far35_run{t}.json').read_text())
            b=h[-1]
            assert b['step']==300 or b['stop']
            assert abs(b['later']-d['own'][:,1].mean())<1e-8
            stats.append([b['stop'],b['step'],b['travel'],b['first']*100,b['later']*100,*(a[0]*[100,100,100,1,100,100,100,100,100]),100*d['time'].mean(),100*d['same'].mean(),100*h[1]['later'],int(lo[6]>=-3 and lo[7]>=-3 and lo[8]>=-3 and not b['stop'])])
        print('<!--',m,np.round(np.mean(stats,0),3).tolist(),'-->')
    print('\n## First success on contacts 2-3, matched exposure, %')
    table('step|common seed count|8|2|0|T')
    for k in range(31):
        a=[[json.loads((root/f'far35_run{m}{i}.json').read_text()) for m in '820T'] for i in range(5)]
        v=[[x[k]['later'] for x in z] for z in a if min(map(len,z))>k]
        if v:row(k*10,len(v),*map(fmt,np.array(v).T))
if __name__=='__main__' and len(list(root.glob('far35_eval??.npz')))==20:summary35()
