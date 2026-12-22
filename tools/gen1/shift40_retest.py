"""Repeat matched first contact assays on the newly fitted arms."""
import shift40_scene as s
from shift40_fit import *
import time
if __name__=='__main__':
    start=time.monotonic()
    for i in range(5):
        for k in ['change','joint']:
            t=k+str(i)
            path=folder40/(t+'.pt')
            while not path.exists():
                if time.monotonic()-start>3400:raise TimeoutError(t)
                time.sleep(10)
            def factory40(name):
                a=model(name)
                a.genes.load_state_dict(torch.load(path,weights_only=True))
                return a
            s.model=factory40
            rows=[]
            for flip in [0,1]:
                for m in range(2):rows.extend(s.scene40(i,flip,m))
            d=s.pd.DataFrame(rows,columns='line flip mirror world t prior role obj alt deg outcome answer'.split())
            assert d.groupby(['flip','world']).size().eq(2).all()
            assert d.groupby('world')['obj'].nunique().max()==1
            d.to_csv(dst/f'shift40_retest{t}.csv',index=False)
            print(t,len(d),flush=True)
