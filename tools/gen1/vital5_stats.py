from vital5_check import *
def summary(arms,first=9991300,name='vital5'):
    stats={}
    ix=np.random.default_rng(511).integers(2048,size=(4000,2048))
    def read(z):
        a,b,c,d,e,f,g=z.T[:7]
        return np.stack([a/b,c/d,e/2048,f/2048,g/2048,z[...,11]/(2048*192)],-1)
    rows={};boot={}
    for arm in arms:
        z=np.concatenate([np.load(work/f'{arm}_{k}.npy') for k in range(first,first+4)])
        rows[arm]=z
        y=z.sum(0)
        alive=np.r_[y[7:11],y[4]]
        boot[arm]=read(z[ix].sum(1))
        stats[arm]=dict(total=y.tolist(),rates=read(y).tolist(),conditional=(alive[1:]/alive[:-1]).tolist(),ci=np.percentile(boot[arm],[2.5,97.5],axis=0).tolist())
        print(arm,y[:7],read(y).round(5),stats[arm]['conditional'])
    pairs=[('on',k) for k in arms if k!='on']+[('off','base')]
    if 'strict' in arms:pairs.extend([('strict',k) for k in ('strictOff','strictLoop','teacher')]+[('strictOff','base')])
    for x,y in pairs:
        gap=rows[x][:,4]-rows[y][:,4]
        ci=np.percentile(boot[x]-boot[y],[2.5,97.5],axis=0)
        stats[x+'-'+y]=dict(win=int(sum(gap>0)),loss=int(sum(gap<0)),ci=ci.tolist())
        print(x,y,sum(gap>0),sum(gap<0),ci[:,:3].round(5))
    np.savez_compressed(dst/(name+'_worlds.npz'),**rows)
    (dst/(name+'_summary.json')).write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    summary(['on','off','loop','base','teacher','invert','strict','strictLoop','strictOff'])

