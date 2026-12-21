"""After all runs finish, lock hashes before the single order readout."""
from key22d import *
files=[f'key22d{r}_{tag}{i}' for r in [2,3] for tag,ii in [('seq',range(4)),('fresh',[1,2,3]),('single',[1,2,3]),('probe',[2])] for i in ii]
def digest():
    return {p:hashlib.sha256((cache/(p+'.pt')).read_bytes()).hexdigest() for p in files}
def summary():
    for name in files:
        path=dst/(name+'.npz')
        if not path.exists():continue
        z=np.load(path)['rows'].mean(1)
        i=int(name[-1])
        root=name[:8]
        law=0 if 'single' in name else i%3
        ref=dst/(root+('fresh'+str(law) if law else 'seq0')+'.npz')
        if not ref.exists():continue
        base=np.load(ref)['rows'][0].mean()
        hit=np.where(z>=base+.05)[0]
        print(name,(100*z).round(2),round(100*(base+.05),2),5*hit[0] if len(hit) else '>20')
def final():
    assert digest()==json.loads((dst/'key22d_hash.json').read_text())
    out=dst/'key22d_order.npz'
    assert not out.exists()
    rows={}
    for name in ['home']+[f'key22d{r}_{t}3' for r in [2,3] for t in ['seq','single']]:
        net,_,_=start() if name=='home' else load(cache/(name+'.pt'))
        net.eval()
        parts=[]
        for j in range(4):
            w=room(512,22480000+j,'order')
            try:
                M.roll(net,w)
                parts.append(w.alive.cpu().numpy())
            finally:w.pool.shutdown()
        rows[name]=np.concatenate(parts)
        print(name,rows[name].mean(),flush=True)
    np.savez_compressed(out,**rows)
if __name__=='__main__':
    if 'lock' in sys.argv:(dst/'key22d_hash.json').write_text(json.dumps(digest(),indent=2))
    elif 'final' in sys.argv:final()
    else:summary()
