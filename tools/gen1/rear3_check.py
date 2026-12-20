"""Freeze, independent interface, and paired development check."""
from rear3 import *
from assay import verify,hashlib
from assay import root,TestRoom
from omit_read import rates
def identity():
    genes=json.loads((dst/'rear3_train.json').read_text())['genes']
    files=['tools/gen1/rear2.py','tools/gen1/rear3.py','tools/gen1/resume601.py','tools/gen1/assay.py','tools/avatar/move_in.py','tools/s5_room_core.py']
    src={f:hashlib.sha256((root/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files}
    src['docs/gen1/resume601_origin.pt']=hashlib.sha256((dst/'resume601_origin.pt').read_bytes()).hexdigest()
    config=dict(genes=genes,code=src,env={'AVATAR_REST_PITCH':12,'skin':0,'miss':0,'agency':0},seed_protocol='E15 7d487e4')
    key=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(config=config,sha256=key)
def candidate(net,seed,on,n=512,law='color',transfer=None,T=384):
    ident=identity()
    assert ident==json.loads((dst/'rear3_identity.json').read_text())
    assert transfer in (None,'carry','fresh')
    w=None if law=='color' else TestRoom(n,seed,law,96 if transfer else 0)
    return life(net,ident['config']['genes'],on,seed,n=n,world=w,reset=96 if transfer=='fresh' else None,T=T,record=law=='color')
def check():
    net=birth()
    for k in range(9982100,9982104):
        for on in map(int,sys.argv[2:] or ('0','1','2')):
            if on==2:
                g=identity()['config']['genes'].copy()
                g[0]=g[1]=0.
                l,y=life(net,g,True,k,512,record=True)
            else:l,y=candidate(net,k,bool(on))
            print(k,on,y.sum(),flush=True)
            np.savez_compressed(dst/f'rear3_dev_{k}_{int(on)}.npz',log=l,y=y)
def read():
    rng=np.random.default_rng(511)
    ids=rng.integers(2048,size=(4000,2048))
    def interval(x):
        print(float(x.mean()),np.percentile(x[ids].mean(1),[2.5,97.5]))
    out=[]
    for m in (0,1):
        def get(key):
            return np.concatenate([np.load(dst/f'rear3_dev_{k}_{m}.npz')[key] for k in range(9982100,9982104)])
        l,y=get('log'),get('y')
        print(m,y.sum());rates(l)
        seen=(l[:,:,6]>=16)&(l[:,:,0]>0);seen[:,:32]=False
        age=np.full(len(l),9);op=np.zeros_like(seen)
        for t in range(353):
            op[:,t]=seen[:,t]&(age>=8)&(l[:,t,4]!=0)
            age=np.where(l[:,t,5]==0,9,np.where(seen[:,t],0,age+1))
        i,t=np.where(op)
        win=l[i[:,None],t[:,None]+np.arange(32)]
        good=((win[:,:,0]>0)&(win[:,:,4]==0)).any(1)
        sums=np.bincount(i,good,minlength=2048);ns=op.sum(1)
        print('reached',sums.sum(),len(i))
        q=np.column_stack([l[:,96,0],l[:,192,0],l[:,288,0],y])
        out.append((sums[ids].sum(1)/ns[ids].sum(1),q,l))
    print('reach CI',np.percentile(out[1][0]-out[0][0],[2.5,97.5]))
    for d in (out[1][1]-out[0][1]).T:interval(d)
    x=out[1][2];y=out[0][2]
    print('actions changed',(((x[:,:,1]!=y[:,:,1])&(x[:,:,0]>0)&(y[:,:,0]>0)).any(1)).sum())
    interval(x[:,192:,0].mean(1)-y[:,192:,0].mean(1))
    interval((((x[:,:,2]<.3)&(x[:,:,5]==0)).sum(1)-((y[:,:,2]<.3)&(y[:,:,5]==0)).sum(1)))
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert len(json.loads((dst/'rear3_train.json').read_text())['rows'])==18
        (dst/'rear3_identity.json').write_text(json.dumps(identity(),indent=2));print(identity()['sha256'])
    elif sys.argv[1]=='check':check()
    elif sys.argv[1]=='read':read()
