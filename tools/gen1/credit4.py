"""Counterfactual copies only. The published training source is read, never rewritten."""
from joint4 import *
from due_order import events
import joint4_train as T
import inspect,subprocess
work=cache/'credit4'
work.mkdir(exist_ok=True)
def locked():
    net=birth()
    paths=['tools/gen1/'+x+'.py' for x in ('joint4','joint4_train','joint4_data','joint4_mix','rear2')]+['docs/gen1/joint4_final.pt','docs/gen1/joint4_final.json']
    subprocess.run(['git','diff','--exit-code','707cb87','--',*paths],check=True)
    cfg=json.loads((dst/'joint4_final.json').read_text())
    assert hashlib.sha256((dst/'joint4_final.pt').read_bytes()).hexdigest()==cfg['joint4_final.pt']
    return net
def fit(mode):
    net=locked()
    folder=work/mode
    folder.mkdir(exist_ok=True)
    src=inspect.getsource(T.train).replace('range(601)','range(1601)').replace('100,300,600','1600,').replace('1.5,2.5','2.75,3.5')
    src=src.replace("cache/'joint4_data.pt'","original/'joint4_data.pt'")
    expression={'replay':'target','habit':'torch.where(o>0,act,target)','plain':'act',
                'shuffle':'shuffle(target,(o>0)&~keep)'}[mode]
    assert src.count('weight=torch.where')==1
    src=src.replace('weight=torch.where','target='+expression+'\n            weight=torch.where')
    def shuffle(t,k):
        z=t.clone();z[k]=t[k].roll(1);return z
    ns=dict(vars(T),cache=folder,original=cache/'joint4_mix',shuffle=shuffle)
    exec(src,ns);ns['train']()
    if mode=='replay':
        a=model(net,folder/'joint4_1_1600.pt');b=model(net,dst/'joint4_final.pt')
        dif=[(x-y).abs().max().item() for x,y in zip(a.parameters(),b.parameters())]
        print('max absolute deviations',dif);assert max(dif)==0
def test(mode):
    net=locked()
    train,arm=mode.split('-')
    m=model(net,dst/'joint4_final.pt' if train=='full' else work/train/'joint4_1_1600.pt')
    class Copy(Native):
        def observe(s,a,al,change):
            super().observe(a,al,change)
            if arm=='nopos':s.val[:,0]=0
            if arm=='noneg':s.val[:,1]=0
            if arm=='foreign':
                k=(s.age==0)&(s.val!=0)
                s.keys=torch.where(k[:,:,None],s.token.roll(1,0)[:,None],s.keys)
    fn=rollout.__wrapped__
    sim=torch.no_grad()(types.FunctionType(fn.__code__,dict(fn.__globals__,Core=Copy),argdefs=fn.__defaults__))
    for seed in range(9990700,9990704):
        l,y=sim(net,m,'on',seed,512,384,None,None,True)
        np.savez_compressed(work/f'{mode}_{seed}.npz',log=l,y=y)
        print(mode,seed,y.mean(),events(l)[3].any(1).mean(),flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if '-' in mode:test(mode)
        else:fit(mode)
