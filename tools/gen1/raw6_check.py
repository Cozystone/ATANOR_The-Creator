from raw6 import *
from due_order import events
import hashlib,subprocess,shutil
def lock():
    def read(name,arm):
        return json.loads((dst/f'raw6_{name}_{arm}.json').read_text())
    def score(t):
        return np.mean(read(t,'on'))-max(0,.45-read(t.split('g')[0],'off')[0])
    tags=[p.name[5:-8] for p in dst.glob('raw6_*_on.json')]
    print(sorted([(round(score(t),4),t) for t in tags],reverse=True))
    tag=max(tags,key=score)
    shutil.copyfile(work/f'{tag}.pt',dst/'raw6.pt')
    ident=dict(tag=tag,tags=sorted(tags),code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),pitch=12)
    for f in ['resume601_origin.pt','raw6.pt']:
        ident[f]=hashlib.sha256((dst/f).read_bytes()).hexdigest()
    ident['id']=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()
    print(ident);(dst/'raw6.json').write_text(json.dumps(ident,indent=2))
def check(arm):
    net=birth();m=load_raw(net,dst/'raw6.pt')
    mode=arm
    if arm in ('perm','rel','invert'):
        mode='on'
        rng=torch.Generator().manual_seed(815)
        if arm=='perm':
            i=torch.where(m.g['rel']>.05)[0]
            m.g['axis'][i]=m.g['axis'][i[torch.randperm(len(i),generator=rng)]]
        if arm=='rel':
            m.g['rel']=m.g['rel'][torch.randperm(len(m.g['rel']),generator=rng)]
        if arm=='invert':
            write=m.write;m.write=lambda d,v,t:write(d,-v,t)
    if arm=='base':
        g=m.g;m=Synapses(net);m.g=g;mode='off'
    for seed in range(9992100,9992104):
        l,y=sim(net,m,mode,seed,512,384,None,None,True)
        i,t,v,r=events(l)
        def hits(mask):
            return [np.bincount(i[mask],a,minlength=512) for a in (r[mask].any(1),None)]
        h=(l[:,:,2]<.3)&(l[:,:,0]>0)
        a=np.column_stack([*hits(t>=0),*hits(v[:,0,2]<.3),y,((l[:,:,5]==0)&h).sum(1),h.sum(1),l[:,::96,0],l[:,192:,0].sum(1)])
        np.save(work/f'{arm}_{seed}.npy',a.astype('i'))
        print(arm,seed,y.mean(),r.any(1).mean(),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='lock':lock()
        elif arg=='stats':
            import vital5_stats as vs
            vs.work=work
            vs.summary(['on','off','base','loop','perm','rel','invert'],9992100,'raw6')
        elif arg.startswith('off:'):
            tag=arg[4:];net=birth();m=load_raw(net,work/f'{tag}.pt')
            l,y=sim(net,m,'off',9992000,256,384,None,None,False)
            (dst/f'raw6_{tag}_off.json').write_text(json.dumps([float(y.mean()),float(l[:,192:,0].mean())]))
        else:check(arg)

