from long17_eval import *
from syn19 import Plastic
import copy,inspect,types
class Bare:
    def __init__(s,net,n,g,on):
        s.net=net;s.g=g;s.eye=torch.eye(9,device=M.DEV)
        s.h=s.eye.new_zeros(n,128);s.r=s.h[:,0];s.last=s.h[:,:9]
        s.tr=s.h.new_zeros(n,128,128)
    def act(s,x):
        p,mode=s.g
        if p and mode!='off':s.h,s.tr=p.step(s.net.cell,x,s.h,s.tr,mode=='shuffle')
        else:s.h=s.net.cell(x,s.h)
        return M.logits9(s.net,s.h,x).argmax(1)
    def observe(s,a,al,dr):s.last=s.eye[a]*al[:,None];s.r=dr*10

def get(tag):
    if tag=='home12':return parent(tag)
    net,_=make()
    d=torch.load(dst/f'syn19_{tag[0]}.pt',weights_only=True,map_location=M.DEV)
    net.load_state_dict(d['net'])
    p=None
    if d['p']:
        p=Plastic().to(M.DEV)
        p.load_state_dict(d['p'])
    return net,(p,tag[1:])
def clone(c,mode):
    if isinstance(c,Real):return twin(c,mode)
    b=Bare(c.net,len(c.h),c.g,None)
    if mode!='all':
        b.h=c.h;b.r=c.r;b.last=c.last
        if mode!='memory':b.tr=c.tr
    return b
def factory(f,**kw):return types.FunctionType(f.__code__,dict(f.__globals__,**kw),argdefs=f.__defaults__)
import long17_eval as orig
def setup(tag):
    cls=Real if tag=='home12' else Bare
    env=dict(vars(orig),get=get,Real=cls,twin=clone,native=native if cls==Real else torch.no_grad()(factory(native.__wrapped__,Core=Bare)))
    for fn in [orig.ordinary,orig.run]:
        src=inspect.getsource(fn).replace('1170','1190').replace('long17_','syn19_').replace("if tag!='home12':","if tag in ('a','b','d'):")
        exec(src,env)
    return env
@torch.no_grad()
def aba(tag):
    net,g=get(tag)
    rows=[]
    for j in range(4):
        w=room(512,11903000+j,'color')
        c=(Real if tag=='home12' else Bare)(net,512,g,'on')
        try:
            play(w,c,192)
            A=w.role.clone()
            change(w,'color',11904000+j)
            play(w,c,144)
            q=[]
            for role in [A,3-A-w.role]:
                b=fork(w);b.store=w.store.clone();b.role=role;b.val=b.effects[role] if hasattr(b,'effects') else torch.tensor([W.GAIN,0.,-W.HARM],device=M.DEV)[role]
                b.food=role.argmin(1).cpu().numpy()
                q.append(summarize(play(b,clone(c,'carry'),96)[0]))
            rows.append(np.stack(q))
        finally:w.pool.shutdown()
    np.savez_compressed(dst/f'syn19_{tag}_aba.npz',rows=np.concatenate(rows,axis=1))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        env=setup(tag)
        env['ordinary'](tag)
        if tag in ['a','b','c','d','e','f','home12']:
            aba(tag)
            for law in ['color','order']:env['run'](tag,law)



