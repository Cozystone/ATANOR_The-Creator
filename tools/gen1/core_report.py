from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def ci(d,scale=100):
    y=np.asarray(d,dtype=float)*scale
    m=y.mean();q=1.96*y.std(ddof=1)/np.sqrt(len(y))
    return f'{m:+.3f} [{m-q:+.3f}, {m+q:+.3f}]'
def read(mode,step='1.5e-05'):
    return np.concatenate([np.load(root/f'coretest_{k}_{mode}_{step}.npy') for k in range(9932100,9932104)])
def report():
    for path in ['neutral','normal','mixed']:
        d=np.load(root/f'core_{path}.npz')
        print(path,[(k,int(z[:,0].sum()),ci(z[:,0]-d['fixed'][:,0])) for k,z in d.items()])
    baseline=np.load(root/'core_live_fixed.npy')
    for m in ['once','twice','small']:
        y=np.load(root/f'core_live_{m}.npy')
        print(m,ci(y[-1,:,0]-baseline[-1,:,0]))
    res={k:read(k) for k in ['fixed','self','all','other']}
    res['dense6']=read('all','6e-05')
    base=res['fixed']
    for name,y in res.items():
        assert np.array_equal(y[:,0],base[:,0])
        delta=y[:,-1,0]-base[:,-1,0]
        print(name,'survivors/meals/harm',y[:,-1,:3].sum(0),'saved/lost',sum(delta>0),sum(delta<0),'survival pp',ci(delta))
        # Relative change in mean per-observation error, linearized paired world interval.
        totals=y[:,1:,4:].sum(1).astype(float)
        for i,k in enumerate(['picture','felt','body']):
            u=totals[:,i];v=totals[:,i+3];r=u.sum()/v.sum()
            print(k,'relative %',ci(r-1+(u-r*v)/v.mean()))
    for k in ['all','other','dense6']:
        print('self vs',k,ci(res['self'][:,-1,0]-res[k][:,-1,0]))
if __name__=='__main__':report()

