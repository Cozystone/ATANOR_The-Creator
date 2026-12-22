import pandas as pd
from pathlib import Path
p=Path("docs/gen1")
def join(kind):
    return pd.concat(pd.read_csv(p/f"{kind}X{i}.csv") for i in range(5))
d=join("swap39_mute").merge(join("path38_").drop(columns=["left","right"]),on=["world","tag","role","law"],validate="one_to_one")
for name,v in [('all',d),('harm',d[d.role==2]),('neutral',d[d.role==1]),('color',d[d.law==0])]:
    t=v[(v.n_x==2)&(v.chosen>=0)&(v.swap>=0)]
    a=t[(t.same0-t.other0)*(t.sameAngle-t.otherAngle)>0]
    near=a.same0<a.other0
    print(name,len(a),'favored',sum(a.chosen.where(near,a.swap)==a.fail),'disfavored',sum(a.swap.where(near,a.chosen)==a.fail))
    m=v[v.deg>0]
    y=pd.concat([m[[k+s for s in ('','all','positive','negative')]].set_axis(['base','off','pos','neg'],axis=1).assign(f=m.fail,o=m.alt) for k in ['left','right']])
    j=y.iloc[:,:4]
    hit=j.eq(y.f,axis=0)
    valid=(hit|j.eq(y.o,axis=0)).all(axis=1)
    print('common',valid.sum(),hit[valid].sum().tolist())

