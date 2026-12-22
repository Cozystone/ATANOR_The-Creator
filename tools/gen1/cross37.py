"""No four-slot input, full gradient. Keep all flow36 probes and safety checks."""
from flow36 import *
store=cache/'cross37'
store.mkdir(exist_ok=True)

def learn37(net,opt,gen,code,seed,arm):
    assert arm=='X'
    net.train()
    w=Rooms(128,seed)
    try:batch=M.live(net,w,gen,sample=0.)
    finally:w.pool.shutdown()
    step36(net,opt,batch,1)
    assert not net.mem32.weight.any() and net.mem32.weight.grad is None

def main37(tag):
    net,opt,gen,code=begin()
    s=int(tag[1])
    file=store/f'{tag}.pt'
    path=dst/f'cross37_run{tag}.json'
    hist=[]
    if file.exists():
        d=torch.load(file,map_location='cpu',weights_only=True)
        hist=d['history']
        net.load_state_dict(d['model']);opt.load_state_dict(d['adam']);net.opt_far.load_state_dict(d['far'])
        gen.set_state(d['generator'])
    for k in range(hist[-1]['step']+1 if hist else 0,301):
        if hist and hist[-1]['stop']:break
        if k:learn37(net,opt,gen,code,32100000+1000*s+k,tag[0])
        if k%10:continue
        q=check36(net,code)
        if not k:assert q['survive']==np.load(dst/'far35_H_0.npy').mean()
        q.update(step=k)
        hist.append({j:(float(v) if isinstance(v,np.floating) else v) for j,v in q.items()})
        print(tag,k,q,flush=True)
        torch.save(dict(history=hist,model=net.state_dict(),adam=opt.state_dict(),far=net.opt_far.state_dict(),generator=gen.get_state()),file.with_suffix('.tmp'))
        file.with_suffix('.tmp').replace(file)
        path.write_text(json.dumps(hist))
    net.eval()
    def make(n,swap=False):
        c=Agent(net,n,code)
        if swap:
            step=c.input32.step
            c.input32.step=lambda x:step(x).roll(1,0)
        return c
    with torch.no_grad():
        out={}
        for mode in ('own','reset','swap'):out[mode]=probes(tag,make,mode)
        for law in ('color','same','time'):
            out[law]=ev.scene(make,law)
            out[law+'swap']=ev.scene(make,law,True)
        out.update(seq=seven(make,'color'),donor=seven(make,'color',True),order=seven(make,'order'))
        a=make(1)
        log,y=factory(prev.native.__wrapped__,Core=lambda net,n,g,on:make(n))(net,a.genes,'on',32924000,N,384,None,None,True)
        i,_,_,h=prev.events(log)
        out['general']=np.column_stack([y,np.bincount(i,h.any(1),minlength=N),np.bincount(i,minlength=N)])

        out['blocks'],out['long'],out['alive']=long36(net,code)
        np.savez_compressed(dst/f'cross37_eval{tag}.npz',**out)

if __name__=='__main__':
    for tag in sys.argv[1:]:main37(tag)
