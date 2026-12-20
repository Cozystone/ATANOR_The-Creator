import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def load(label):
    runs=[]
    for seed in range(9950300,9950304):
        with np.load(root/f'bridge_{seed}_{label}.npz') as z:
            assert np.array_equal(z['y'],z['checkpoints'][-1,:,:3])
            runs.append((z['checkpoints'],z['log']))
    return np.concatenate([a for a,b in runs],1),np.concatenate([b for a,b in runs])
def ci(d):
    d=d.astype(float)
    m=d.mean();h=1.96*d.std(ddof=1)/len(d)**.5
    return f'{m:+.3f} [{m-h:+.3f}, {m+h:+.3f}]'
def report():
    base,lo=load('mute_0.0')
    self,ls=load('residenergy_0.25')
    sham,lx=load('residenergyshuf_0.25')
    assert np.array_equal(base[-1,:,3],self[-1,:,3]) and np.array_equal(base[-1,:,3],sham[-1,:,3])
    before=np.arange(1152)[None]<=base[-1,:,3,None]
    assert np.array_equal(lo[before],ls[before]) and np.array_equal(lo[before],lx[before])
    print('first event by 384',int((base[-1,:,3]<384).sum()))
    for j in [1,5]:
        T=(j+1)*192
        print(T,'survival meals harms (base/self/sham)')
        for arr in (base,self,sham):print(arr[j,:,:3].sum(0).astype(int))
        for name,arr,log in [('base',base,lo),('sham',sham,lx)]:
            diff=self[j,:,:3]-arr[j,:,:3]
            d=diff[:,0]
            print(name,'saved lost',int((d>0).sum()),int((d<0).sum()),'survival pp',ci(100*d),'meals',ci(diff[:,1]),'harm',ci(diff[:,2]))
            print('alive ticks',ci(ls[:,:T,1].sum(1)-log[:,:T,1].sum(1)))
        print('at least one different decision',np.any(ls[:,:T,0]!=lo[:,:T,0],axis=1).sum())
        for label,mask in [('both live',(base[j,:,0]+self[j,:,0])==2),('both die',(base[j,:,0]+self[j,:,0])==0),('discordant',base[j,:,0]!=self[j,:,0])]:
            print(label,mask.sum(),'net meals',(self[j,mask,1]-base[j,mask,1]).sum())
    print('age totals')
    print(np.stack([a[:,:,0].sum(1) for a in (base,self,sham)]))
if __name__=='__main__':report()
