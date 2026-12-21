from rung29_tables import *
def limits():
    print('## Query-only read interventions on identical histories (%)')
    header('arm','law','actual','always','never','oracle','both wrong','closed to open gain pp')
    for p in sorted(dst.glob('rung29_force*.npz')):
        tag,law=p.stem[12:].split('_')
        a=load(p.stem[7:]);o,y,on,off=a.reshape(-1,4).T
        assert np.array_equal(y,np.where(o,on,off))
        upper=np.maximum(on,off).mean()
        row(tag,law,*map(pct,[y.mean(),on.mean(),off.mean(),upper,1-upper]),pct((on-off)[o==0].mean()) if (o==0).any() else '-')
if __name__=='__main__':limits()
