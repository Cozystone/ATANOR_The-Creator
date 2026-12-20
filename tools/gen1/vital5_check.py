from vital5 import *
import hashlib,subprocess,shutil
def freeze():
    def read(tag):return json.loads((dst/f'vital5_{tag}.json').read_text())
    floor=np.mean(read('base')['off'])
    def score(tag):
        r=read(tag)
        return np.mean(r['on'])-max(0.,floor-np.mean(r['off']))
    tags=sorted(p.stem[7:] for p in dst.glob('vital5_*.json') if (work/(p.stem[7:]+'.pt')).exists())
    print(sorted([(round(score(t),4),t) for t in tags],reverse=True))
    tag=max(tags,key=score)
    shutil.copyfile(work/(tag+'.pt'),dst/'vital5.pt')
    ident=dict(tag=tag,tags=tags,code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),pitch=12)
    for f in ['resume601_origin.pt','vital5.pt']:
        ident[f]=hashlib.sha256((dst/f).read_bytes()).hexdigest()
    ident['id']=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()
    print(ident);(dst/'vital5.json').write_text(json.dumps(ident,indent=2))
def check(arm):
    from due_order import events
    net=birth()
    m=Synapses(net) if arm=='base' else model(net,dst/('joint4_final.pt' if arm=='teacher' else 'vital5.pt'))
    p={'teacher':'on','base':'off'}.get(arm,arm)
    for seed in range(9991300,9991304):
        l,y=life(net,m,p,seed,512,384,None,None,True)
        i,t,v,h=events(l)
        def hits(sel):
            return [np.bincount(i[sel],a,minlength=512) for a in (h[sel].any(1),None)]
        hungry=(l[:,:,2]<.3)&(l[:,:,0]>0)
        z=np.column_stack([*hits(t>=0),*hits(v[:,0,2]<.3),y,((l[:,:,5]==0)&hungry).sum(1),hungry.sum(1),l[:,::96,0],l[:,192:,0].sum(1)])
        np.save(work/f'{arm}_{seed}.npy',z.astype('i'))
        print(arm,seed,y.mean(),h.any(1).mean(),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='freeze':freeze()
        else:check(arg)
