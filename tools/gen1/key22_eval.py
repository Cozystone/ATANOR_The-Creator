from key22 import *
from path21_recall import Recall
from scale20td_eval import get as scale
from syn19_stats import ci
class Erase(Recall):
    rate=1.
    donor='erase'
def load(tag):
    if tag=='erase':return Erase,*scale('t'),'on'
    net,g=parent('home12')
    if tag=='home':return Real,net,g,'on'
    if tag=='bare':return Bare,net,(None,'off'),'off'
    p=Fast().to(M.DEV)
    p.load_state_dict(torch.load(dst/'key22.pt',weights_only=True,map_location=M.DEV))
    return Life,net,p,tag
@torch.no_grad()
def evaluate(tag,law):
    cls,net,g,mode=load(tag)
    data=[]
    for j in range(4):
        seed=22200000+1000*['color','switch','place','time','order'].index(law)+j
        n=512
        if law=='color':
            log,y=factory(native.__wrapped__,Core=cls)(net,g,mode,seed,n,384,None,None,True)
            i,_,win,h=events(log)
            data.append(np.column_stack([y,np.bincount(i,h.any(1),minlength=n),np.bincount(i,minlength=n)]))
            continue
        c=cls(net,n,g,mode)
        w=room(n,seed,'color' if law=='switch' else law)
        try:
            if law=='switch':
                play(w,c,96)
                change(w,'color',seed+100)
            y,_=play(w,c,288 if law=='switch' else 384)
            data.append(torch.stack([y[:,-1,1],y[:,:96,4].amax(1),y[:,:,4].amax(1)],1).numpy())
        finally:w.pool.shutdown()
    a=np.concatenate(data)
    print(tag,law,a.mean(0),a[:,1].sum()/max(1,a[:,2].sum()),flush=True)
    np.savez_compressed(dst/f'key22_{tag}_{law}.npz',rows=a)
@torch.no_grad()
def trace():
    cls,net,g,mode=load('on')
    w=room(512,22205000,'color')
    c=cls(net,512,g,mode)
    out=[]
    for t in range(384):
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        a=c.act(x);al=w.alive.clone();f=c.f
        dr,_,_=w.step(a);c.observe(a,al,dr)
        if t%2:continue
        ix=torch.where(w.alive)[0];d=ix.roll(1)
        e=c.e.clone();e[ix]=c.e[d]
        other=g.write(c.h,c.last,e,f)
        alt=c.f.clone()
        alt[ix]=g.write(c.h[d],c.last[d],e[ix],f[ix])
        x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
        u=net.cell(x,c.h)
        def decision(z):return M.logits9(net,g.read(u,z),x).argmax(1)
        ref=decision(c.f)
        out.append(torch.stack([w.alive,ref!=decision(other),ref!=decision(alt)],1).sum(0))
    w.pool.shutdown()
    z=torch.stack(out).cpu().numpy()
    print(z.sum(0))
    np.savez_compressed(dst/'key22_flip.npz',rows=z)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='trace':trace();continue
        for law in (['switch'] if t=='erase' else ['color','switch'] if t=='wrong' else ['color','switch','place','time','order']):
            evaluate(t,law)
