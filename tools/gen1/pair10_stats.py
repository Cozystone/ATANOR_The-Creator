from assay import np,json,dst
rng=np.random.default_rng(10012)
def index(n):return rng.integers(n,size=(4000,n))
def ci(x):
    return [float(x.mean()),*np.percentile(x[ix].mean(1),[2.5,97.5]).tolist()]
def detail(x):
    q,al,start,h,f,b=x.transpose(4,0,1,2,3)
    time=96-(f.cumsum(-1)>0).sum(-1)
    harm=(b*(h.cumsum(-1)>1)*(f.cumsum(-1)==0)).sum(-1)
    return dict(q=q.mean(-1),survive=al[...,-1],T=time,refind=(time<96).astype(float),
                contact=h.max(-1),harm=harm)
def late(x):return x[-3:].mean(0)
def early(x):return x[:3].mean(0)
def read(law):
    new,base=[detail(np.load(dst/f'pair10_{tag}_{law}_0.npz')['log'].astype(float)) for tag in ['new','base']]
    r={}
    for k in new:
        n,b=new[k],base[k]
        r[k]=dict(new=n.mean(2).tolist(),base=b.mean(2).tolist(),
                  late_change=ci(late(n[:,0]-b[:,0])),early_minus_late=ci(early(n[:,0])-late(n[:,0])))
        if k in ('q','survive'):
            def advantage(x):return x[:,0]-x[:,1]
            def safe(part):
                return part(n[:,0])-np.maximum(part(n[:,1]),part(b[:,1]))
            r[k].update(late_gain=ci(late(advantage(n))),
                growth=ci(late(advantage(n))-early(advantage(n))),
                guarded=ci(safe(late)-np.maximum(safe(early),early(advantage(b)))),
                control_change=ci(late(n[:,1]-b[:,1])))
    for tag,x in [('new',new),('base',base)]:
        r[tag+'_harm_per_contact_life']=[float(x['harm'][s,0].sum()/x['contact'][s,0].sum()) for s in [slice(0,3),slice(-3,None)]]
    return r
ix=index(512)
out={law:read(law) for law in ['color','order']}
ix=index(2048)
x,y=[np.load(dst/f'pair10_preserve_{tag}.npz')['a'] for tag in ['new','base']]
def rate(x):return x[...,0].sum(-1)/x[...,1].sum(-1)
def boot(x):return x[:,0][ix].sum(1)/x[:,1][ix].sum(1)
out['preservation']=dict(reach=[rate(x),rate(y)],survival=[x[:,2].mean(),y[:,2].mean()],
    survival_delta=ci(x[:,2]-y[:,2]),reach_ci=np.percentile(boot(x)-boot(y),[2.5,97.5]).tolist())
(dst/'pair10_stats.json').write_text(json.dumps(out,indent=2))
print(out['preservation'])
for law in ['color','order']:
    r=out[law]
    for k in ['q','survive','T','refind']:
        a=np.array(r[k]['new'])
        print(law,k,early(a),late(a),'base',late(np.array(r[k]['base'])),{j:np.round(v,4).tolist() for j,v in r[k].items() if j not in ('new','base')})
    print(r['new_harm_per_contact_life'])
