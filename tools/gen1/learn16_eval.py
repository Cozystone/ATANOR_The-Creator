from learn16 import *
from freq15_stats import ci,read
import freq15_eval as prev,inspect
def test(tag):
    weights=None if tag=='parent' else torch.load(dst/'learn16_rejected.pt',weights_only=True,map_location=M.DEV)
    src=inspect.getsource(prev.ordinary).replace('freq15_','learn16_').replace('11500000','11600000')
    env=dict(vars(prev),get=lambda _:agent(weights))
    exec(src,env)
    env['ordinary'](tag)
    for law in ['order','place','time']:
        rows=[]
        for i in range(4):
            rows.append(probe(tag,weights,11601000+i,512,law,True))
            print(tag,law,i,flush=True)
        np.savez_compressed(dst/f'learn16_{tag}_{law}.npz',rows=np.concatenate(rows,axis=1))

def history():
    src=inspect.getsource(prev.run).replace("tag!='home12'",'True').replace("f'freq15_","f'learn16_")
    env=dict(vars(prev))
    exec(src,env)
    for law in ['color','order']:
        env['run']('home12',law)
        a=load('home12',law)
        assert np.array_equal(a[:,0],read('home12',law)[:,0])
        out={}
        for tag in ['home12','freq15_0','freq15_1','freq15_3']:
            y=a if tag=='home12' else read(tag,law)
            out[tag]=[]
            for v in y:
                m=v[0,:,2]>0
                out[tag].append([int(m.sum()),float((v[0,m,1]-v[3,m,1]).mean()),float((v[3,m,0]-v[0,m,0]).mean())])
        (dst/f'learn16_history_{law}.json').write_text(json.dumps(out,indent=2))
def load(tag,law):return np.load(dst/f'learn16_{tag}_{law}.npz')['rows'].astype(float)
def report():
    a,b=[load(t,'ordinary') for t in ['candidate','parent']]
    def rate(x):return x[:,0].sum()/x[:,1].sum()
    i=np.random.default_rng(191).integers(len(a),size=(4000,len(a)))
    def boot(x):return x[:,0][i].sum(1)/x[:,1][i].sum(1)
    r=dict(reach=[rate(a),rate(b)],survival=[a[:,2].mean(),b[:,2].mean()],survival_diff=ci(a[:,2]-b[:,2]),reach_diff=np.percentile(boot(a)-boot(b),[2.5,97.5]).tolist())
    print(r)
    for law in ['order','place','time']:
        a,b=[load(t,law) for t in ['candidate','parent']]
        common=(a[:3,:,2]*b[:3,:,2]).all(0)
        r[law]={}
        for name,m in [('birth',np.ones(len(common),bool)),('common',common)]:
            e,l,s,h,z=a[:,m]
            u,v,w=b[:3,m]
            q=dict(n=int(m.sum()),t=[x[:,0].mean() for x in [e,l,s,u,v,w]],early=ci(e[:,1]-u[:,1]),stable=ci(s[:,1]-w[:,1]),own=ci(e[:,0]-l[:,0]),diverse=ci(s[:,0]-l[:,0]),parent=ci(v[:,0]-l[:,0]),memory=ci(z[:,0]-h[:,0]),whole=ci(l[:,4]-v[:,4]))
            r[law][name]=q
            print(law,name,q)
    (dst/'learn16_stats.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='history':history()
    elif sys.argv[1]=='report':report()
    else:test(sys.argv[1])

