"""Preservation and transfer only. No fitted parameter is selected here."""
from rung23_eval import *
@torch.no_grad()
def check(tag,law):
    net,g=parent('home12')
    cls=Real if tag=='home' else bind(int(tag[0]),tag[1:])
    out=[]
    n=512
    for j in range(4):
        seed=23400000+j*10+['color','switch','order'].index(law)
        if law=='color':
            log,y=factory(native.__wrapped__,Core=cls)(net,g,'on',seed,n,384,None,None,True)
            i,_,win,h=events(log)
            out.append(np.column_stack([y,np.bincount(i,h.any(1),minlength=n),np.bincount(i,minlength=n)]))
            continue
        w=room(n,seed,'order' if law=='order' else 'color')
        c=cls(net,n,g,'on')
        try:
            play(w,c,96)
            if law=='switch':
                change(w,'color',seed+100)
                y,_=play(w,c,288)
                out.append(torch.stack([y[:,-1,1],y[:,:96,4].amax(1),y[:,:,4].amax(1)],1).cpu().numpy())
                continue
            seen=[w.map.clone()]
            rows=[]
            for k in range(7):
                rng=torch.Generator(device=M.DEV).manual_seed(seed+100+k)
                while True:
                    m=torch.rand(n,9,device=M.DEV,generator=rng).argsort(1)%3
                    if not (m[None]==torch.stack(seen)).all(-1).any():break
                w.map=m;seen.append(m)
                y,_=play(w,c,96)
                rows.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1).cpu().numpy())
            out.append(np.stack(rows))
        finally:w.pool.shutdown()
    z=np.concatenate(out,axis=int(law=='order'))
    np.savez_compressed(dst/f'rung23_{law}_{tag}.npz',rows=z)
    if law=='order':print(tag,law,(z[:,:,1].sum(1)/z[:,:,0].sum(1)).mean(),z[-1,:,2].mean(),flush=True)
    else:print(tag,law,z.mean(0),z[:,1].sum()/max(1,z[:,2].sum()),flush=True)
if __name__=='__main__':
    for law in ('color','switch','order'):
        for tag in ['home','0on','1on']+(['0other','1other'] if law=='color' else []):check(tag,law)
