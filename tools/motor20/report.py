from cohort import dst
import numpy as np,json
from readout import ci
def load(p):
    x=np.array(json.loads(p.read_text()))
    assert x.shape==(2048,11)
    return x

if __name__=='__main__':
    tables={}
    for cond in ['fixed','flip']:
        tab={p.stem.split('_')[0]:load(p) for p in dst.glob('*_'+cond+'.json')}
        a=tab['learned']
        tables[cond]=a
        for name,b in sorted(tab.items()):
            d=a[:,6]-b[:,6]
            print(cond,name,int(b[:,6].sum()),(b[:,1]+b[:,7]).mean(),(b[:,2]+b[:,8]).mean(),ci(d),sum(d>0),sum(d<0))
            if cond=='flip':
                both=(a[:,0]*b[:,0])>0
                fed=(b[:,7]>0)
                print('alive at reversal, fed, fed and survived',sum(b[:,0]),sum(fed),sum(fed*b[:,6]),'paired faster for shared survivors',ci((b[:,3]-a[:,3])[both]))
    assert np.array_equal(tables['fixed'][:,:3],tables['flip'][:,:3])
