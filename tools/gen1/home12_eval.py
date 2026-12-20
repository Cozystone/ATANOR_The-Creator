"""Fresh paired physical worlds, no added decision path in the bare assay."""
from pair10_joint import *
from home12 import Switch
from joint4 import life as native
from due_order import events
class Bare(Real):
    def act(s,x):
        s.h=s.net.cell(x,s.h)
        return M.logits9(s.net,s.h,x).argmax(1)
    def observe(s,a,al,change):
        s.r=10*change
        s.last=s.eye[a]*al[:,None]

def get(tag):
    net,g=make()
    if tag.startswith('trained'):
        net.load_state_dict(torch.load(dst/'home12.pt',map_location=M.DEV,weights_only=True))
    if tag=='trainedrefit':g=model(net,dst/'home12_refit.pt')
    return net,g
@torch.no_grad()
def test(tag,law,stable=False):
    net,g=get(tag)
    n=256
    cls=Bare if tag.endswith('bare') else Real
    c=cls(net,n,g,'on')
    w=room(n,10202000+(law=='order'),law)
    results=[]
    try:
        play(w,c,96,True)
        for k in range(7):
            seed=10202300+k
            if not stable:change(w,law,seed)
            rows=[]
            for mode in (['carry'] if stable else (['carry','all'] if cls==Bare else ['carry','memory','all','block'])):
                b=fork(w)
                if stable:
                    for j in range(k+1):change(b,law,10202300+j)
                if cls==Bare:
                    child=cls(net,n,g,'on')
                    if mode=='carry':
                        for key in ['h','r','last']:setattr(child,key,getattr(c,key).clone())
                else:child=twin(c,mode)
                y,_=play(b,child,96)
                rows.append(y)
            results.append(torch.stack(rows))
            print(tag,law,stable,k,[round(float(a[:,:,4].any(1).float().mean()),3) for a in rows],flush=True)
            if k<6:play(w,c,96,True)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'home12_{tag}_{law}_{int(stable)}.npz',log=torch.stack(results).numpy())

def short(tag):
    net,g=get(tag)
    rows=[]
    for i in range(4):
        n=512
        w=Switch(n,10203000+i)
        h=[]
        M.roll(net,w,beat=lambda b:h.append(torch.stack([b.al,w.meals],1)))
        w.pool.shutdown()
        z=torch.stack(h,1).cpu().numpy();ix=np.arange(n);t=w.cut
        m=z[ix,t-1,1]
        rows.append(np.column_stack([z[ix,t,0],z[ix,t+95,1]>m,z[:,-1,1]>m,w.alive.cpu().numpy()]))
        print(tag,i,rows[-1].mean(0),flush=True)
    np.savez_compressed(dst/f'home12_{tag}_short.npz',a=np.concatenate(rows))
def home(tag):
    net,g=get(tag)
    rows=[]
    for i in range(4):
        l,y=native(net,g,'on',10204000+i,512,384,None,None,True)
        ix,t,v,h=events(l)
        rows.append(np.column_stack([np.bincount(ix,h.any(1),minlength=512),np.bincount(ix,minlength=512),y]))
        print(tag,i,y.mean(),h.any(1).mean(),flush=True)
    np.savez_compressed(dst/f'home12_{tag}_home.npz',a=np.concatenate(rows))
if __name__=='__main__':
    for case in sys.argv[2:]:
        if case=='short':short(sys.argv[1])
        elif case=='home':home(sys.argv[1])
        else:test(sys.argv[1],case.split('-')[0],'-' in case)
