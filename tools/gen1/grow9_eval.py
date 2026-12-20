from grow9 import *
from rear2 import life
from due_order import events
import types

def copy_body(c,mode='carry'):
    assert mode in ('carry','memory','all','static','block')
    b=Plastic(c.net,len(c.h),c.genes,'on')
    for key,x in vars(c).items():
        if torch.is_tensor(x) and (mode!='all' or key=='theta'):
            setattr(b,key,x.clone())
    if mode=='memory':
        b.keys.zero_();b.age.zero_();b.val.zero_()
    b.block=mode=='block'
    b.fixed=mode=='static'
    return b

def candidate(net,g,n):
    c=Plastic(net,n,g,'on')
    c.theta.copy_(torch.tensor(json.loads((dst/'grow9_round3.json').read_text())['winner']))
    return c

@torch.no_grad()
def assess(tag):
    n=512
    net,g=make()
    base=Native(net,n,g,'on') if tag=='parent' else candidate(net,g,n)
    if tag not in ('parent','young','youngblock'):
        practice(base,1,9996100)
    for law in ['color','order']:
        if tag=='parent':
            c=Native(net,n,g,'on')
        else:c=copy_body(base,{'young':'all','youngblock':'block'}.get(tag,tag))
        seed=9996200+(law=='order')
        w=room(n,seed,law)
        fn=life.__wrapped__
        run=types.FunctionType(fn.__code__,dict(fn.__globals__,Core=lambda *args:c),argdefs=fn.__defaults__)
        l,y=run(net,g,'on',seed,n,384,w,None,True)
        m=np.cumsum((l[:,:,5]==0)&(l[:,:,0]>0),axis=1)
        first=384-(m>=1).sum(1)
        second=384-(m>=2).sum(1)
        i,t,v,h=events(l)
        a=np.column_stack([first,second,y,np.bincount(i,h.any(1),minlength=n),np.bincount(i,minlength=n)])
        if law=='order':a[:,3:]=0
        print(tag,law,a.mean(0),flush=True)
        np.savez_compressed(dst/f'grow9_{tag}_{law}.npz',rows=a)

if __name__=='__main__':
    for arg in sys.argv[1:]:assess(arg)
