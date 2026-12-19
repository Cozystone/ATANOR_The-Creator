"""Report, no simulator. CI uses matched births or fork indices."""
from readout import *
def analyze():
    lives={}
    for p in sorted(dst.glob('route_*.json')):
        name=p.stem[6:]
        y=np.array(json.loads(p.read_text()))
        assert y.shape==(2048,5) and np.isfinite(y).all()
        lives[name]=y
        print(name,int(y[:,0].sum()),y.mean(0).round(5))
    for k,v in lives.items():
        if k=='route':continue
        d=lives['route']-v
        print('route minus',k,'survival',ci(d[:,0]),int((d[:,0]>0).sum()),int((d[:,0]<0).sum()))
        if k=='base':
            print('meals, harms',ci(d[:,2]),ci(d[:,3]))
    for file in ['choice','fresh']:
        if not (dst/(file+'.csv')).exists():continue
        r=np.loadtxt(dst/(file+'.csv'),delimiter=',')
        v=r[:,:5]
        a=r[:,5:(12 if file=='choice' else 10)].astype(int)
        best=v.max(1,keepdims=True)
        gap=best-np.take_along_axis(v,a,axis=1)
        g=gap/(best-v.mean(1,keepdims=True))
        unique=((best-v<=1e-6).sum(1)==1)
        print(file,'hits within 1e-6', (gap<=1e-6).mean(0),'unique',unique.sum(),(gap[unique]<=1e-6).mean(0))
        if file=='fresh':
            print('random', (best-v<=1e-6).mean())
            print('unique reduction',ci(g[unique,0]-g[unique,1]))
            print('hit increase',ci((gap[:,1]==0).astype(float)-(gap[:,0]==0)))
if __name__=='__main__':analyze()
