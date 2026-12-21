from scale20td import *
from syn19_eval import orig,factory,native,room,play,change,fork,summarize
from syn19_stats import ci
import syn19_eval as prev
def get(tag):
    net,g=parent('home12')
    if tag=='home12':return net,(g,None)
    d=torch.load(dst/f'scale20_{tag[0]}.pt',map_location=M.DEV,weights_only=True)
    net.load_state_dict(d['net'])
    p=None
    if d['p'] and not tag.endswith('off'):
        p=Bound().to(M.DEV);p.load_state_dict(d['p']);p.limit=tag[0]=='t' and 'raw' not in tag
        if 'wrong' in tag:p.mode='wrong'
        if 'shuffle' in tag:p.mode='shuffle'
    return net,(g,p)
def twin(c,mode):
    b=Agent(c.net,len(c.h),(c.genes,c.pl),'on')
    if mode!='all':
        for k,v in vars(c).items():
            if torch.is_tensor(v) and not (mode=='memory' and k=='slow'):setattr(b,k,v.clone())
    return b
@torch.no_grad()
def first(tag):
    net,g=get(tag)
    data=[]
    for j in range(4):
        c=Agent(net,512,g,'on')
        w=room(512,12002000+j*10,'color')
        try:
            play(w,c,96)
            change(w,'color',12002100+j*10)
            data.append(summarize(play(w,c,96)[0]))
        finally:w.pool.shutdown()
    np.savez_compressed(dst/f'scale20_{tag}_first.npz',rows=np.concatenate(data))
@torch.no_grad()
def trace(tag):
    net,g=get(tag);p=g[1]
    p.monitor=[]
    w=Triple(128,191011)
    c=Agent(net,128,g,'on')
    arr=[]
    for i in range(6):
        play(w,c,64)
        arr.append((c.slow*p.alpha).abs().mean(0).cpu().numpy())
    w.pool.shutdown()
    z=torch.stack(p.monitor).cpu().numpy()
    np.savez_compressed(dst/f'scale20_{tag}_trace.npz',summary=z,connections=np.stack(arr))
    print(tag,z.mean(0),flush=True)
if __name__=='__main__':
    env=dict(vars(orig),get=get,Real=Agent,twin=twin,native=torch.no_grad()(factory(native.__wrapped__,Core=Agent)),clone=twin,Agent=Agent)
    for fn in [orig.ordinary,orig.run,prev.aba]:
        src=inspect.getsource(fn).replace('1170','1200').replace('1190','1200').replace('long17_','scale20_').replace('syn19_','scale20_').replace("if tag!='home12':","if tag in ('t',):").replace("(Real if tag=='home12' else Bare)","Agent")
        exec(src,env)
    for tag in sys.argv[1:]:
        env['ordinary'](tag)
        first(tag)
        if tag in ['t','tshuffle']:trace(tag)
        if tag in ['t']:
            env['aba'](tag)
            for law in ['color','order']:env['run'](tag,law)


