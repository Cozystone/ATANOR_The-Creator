"""Longer strict training. Only bodily-change comparisons supervise decisions."""
import vital5_strict as s
from vital5_check import *
import inspect
def fit():
    src=inspect.getsource(s.fit).replace('range(1,1501)','range(1,4001)').replace('regress(data,1)','regress(data,span)')
    src=src[:src.index('    with torch.no_grad():')]+'''
        if step in (2500,4000):
            state=m.state_dict()
            state['slope']=state['slope'].clone()
            state['slope'][0].mul_(1.4)
            state['slope'][1].mul_(.2)
            torch.save(state,work/f'long{span}_{step}.pt')
            print(span,step,float(loss.detach()),flush=True)
'''
    for span in [1,2]:
        ns=dict(vars(s),span=span,work=work)
        exec(src,ns);ns['fit']()
def dev(tag):
    net=birth()
    m=Synapses(net) if tag=='base' else model(net,work/f'long{tag}.pt')
    res={}
    for arm in (['off'] if tag=='base' else ['off','on']):
        l,y=life(net,m,arm,9991400,512,384,None,None,False)
        res[arm]=[float(y.mean()),float(l[:,192:,0].mean())]
        print(tag,arm,res[arm],flush=True)
    (dst/f'vital5_long{tag}.json').write_text(json.dumps(res))
def lock():
    def get(tag):return json.loads((dst/f'vital5_long{tag}.json').read_text())
    def score(tag):
        r=get(tag)
        return np.mean(r['on'])-max(0,np.mean(get('base')['off'])-np.mean(r['off']))
    tag=max(['1_2500','1_4000','2_2500','2_4000'],key=score)
    shutil.copyfile(work/f'long{tag}.pt',dst/'vital5_long.pt')
    cfg=dict(tag=tag,code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),pitch=12)
    for f in ['resume601_origin.pt','vital5_long.pt']:cfg[f]=hashlib.sha256((dst/f).read_bytes()).hexdigest()
    cfg['id']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    print(cfg);(dst/'vital5_long.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='fit':fit()
        elif a=='lock':lock()
        elif a=='summary':
            from vital5_stats import summary
            summary(['on','off','base','teacher','loop'],9991500,'vital5_long')
        elif a in ['on','off','loop','base','teacher']:
            ns=dict(globals())
            exec(inspect.getsource(check).replace('999130','999150').replace('vital5.pt','vital5_long.pt'),ns)
            ns['check'](a)
        else:dev(a)
