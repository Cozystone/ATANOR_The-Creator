from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def ci(x):
    x=x.astype(float)
    m=x.mean()*100;w=196*x.std(ddof=1)/len(x)**.5
    return f'{m:+.2f} [{m-w:+.2f},{m+w:+.2f}]'
def read(mode):
    result=[]
    for k in range(9940300,9940304):
        with np.load(root/f'judge_{k}_{mode}_{"0.0" if mode=="fixed" else "0.001"}.npz') as f:
            result.append((f['end'],f['log']))
    return tuple(np.concatenate(x) for x in zip(*result))
def report():
    base,b=read('fixed')
    own,s=read('fittest')
    for name in ['fixed','fittest','fit','fittestshuffle','fittestfirst']:
        y,h=read(name)
        diff=y[:,0]-base[:,0]
        print(name,y[:,:3].sum(0).astype(int),int((diff>0).sum()),int((diff<0).sum()),ci(diff),'vs selected',ci(y[:,0]-own[:,0]))
        if name=='fittestfirst':
            r=(b[:,:,1]!=h[:,:,1])&(b[:,:,0]>0)
            q=(b[:,:,1]!=s[:,:,1])&(b[:,:,0]>0)
            assert np.array_equal(r.any(1),q.any(1))
            assert np.array_equal(r.argmax(1),q.argmax(1))
            i=r.any(1)
            print('first',i.sum(),'median',np.median(r.argmax(1)[i]),'conditional',ci(diff[i]))
            print('oracle within two trajectories',np.maximum(y[:,0],base[:,0]).sum())
            print('after first vs first alone',ci(own[:,0]-y[:,0]))
            for lo,hi in [(0,32),(32,96),(96,192),(192,384)]:
                m=i&(r.argmax(1)>=lo)&(r.argmax(1)<hi)
                if m.any():print('first in',lo,hi,m.sum(),(diff[m]>0).sum(),(diff[m]<0).sum())
            print('same arm from first to end',np.array_equal(y[~i,:3],base[~i,:3]))
    for name in ['fixed','all']:
        d=np.load(root/f'judge_long_{name}.npy')
        print(name,'alive',d[3::4,:,0].sum(1),'events',np.percentile(d[3,:,3],[10,50,90]))
if __name__=='__main__':report()

