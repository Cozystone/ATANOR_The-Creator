from credit4 import *
def rows(mode):
    r=[]
    for seed in range(9990700,9990704):
        with np.load(work/f'{mode}_{seed}.npz') as z:l,y=z['log'],z['y']
        i,t,v,h=events(l)
        hungry=l[:,:,2]<.3
        r.append(np.column_stack([np.bincount(i,h.any(1),minlength=512),np.bincount(i,minlength=512),y,((l[:,:,5]==0)&hungry).sum(1)]))
    return np.concatenate(r).astype('i')
def read(z):
    return np.stack([z[...,0]/z[...,1],z[...,2]/2048,z[...,3]/2048],-1)
if __name__=='__main__':
    locked()
    a={k:rows(k) for k in ['habit-self','plain-self','shuffle-self','habit-foreign','full-foreign','full-nopos','full-noneg','full-invert']}
    with np.load(dst/'joint4_worlds.npz') as z:
        for k,j in [('full-self','on'),('loop','loop')]:a[k]=z[j][:,[0,1,4,5]]
    np.savez_compressed(dst/'credit4_rows.npz',**a)
    rng=np.random.default_rng(511)
    samples={}
    for block in [1,16]:
        ix=rng.integers(2048//block,size=(4000,2048//block))
        b={k:read(z.reshape(-1,block,4).sum(1)[ix].sum(1)) for k,z in a.items()}
        b['interaction']=b['full-self']-b['habit-self']-b['full-foreign']+b['habit-foreign']
        samples[block]=b
    out={}
    for k,z in a.items():
        d=a['full-self'][:,2]-z[:,2]
        out[k]=dict(counts=z.sum(0).tolist(),rates=read(z.sum(0)).tolist(),win=int((d>0).sum()),loss=int((d<0).sum()))
        for block,b in samples.items():
            out[k][f'full_minus_arm_ci{block}']=np.percentile(b['full-self']-b[k],[2.5,97.5],axis=0).tolist()
        print(k,z.sum(0),np.round(read(z.sum(0))*100,2),np.round(np.array(out[k]['full_minus_arm_ci1'])[:,:2]*100,2))
    for block,b in samples.items():
        out[f'interaction{block}']=np.percentile(b['interaction'],[2.5,50,97.5],axis=0).tolist()
        print(block,np.round(np.array(out[f'interaction{block}'])*100,2))
    (dst/'credit4_stats.json').write_text(json.dumps(out,indent=2))
