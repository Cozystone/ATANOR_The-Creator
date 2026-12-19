"""Post hoc descriptive decomposition; no agent reads these channels."""
from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parents[2]/'docs/motor20'
t=np.arange(384)[None,:]
i=np.arange(2048)
def first(m):
    return np.where(m.any(1),m.argmax(1),384)
def load(mode):
    x=np.load(D/(mode+'_audit.npz'))['trace']
    live,a,b,p,r,m,h=x.transpose(2,0,1)
    active=(live>0)&(t>=32)
    hit=(r==0)&(a==4)&active
    fed=first(hit)
    reach=active&(r==0)
    seen=active&(p>=16)
    survive=np.array(json.loads((D/(mode+'_fixed.json')).read_text()))[:,6]>0
    last=np.where(hit,t,31).max(1)
    tail=active&(t>last[:,None])
    return locals()
def describe(d,g):
    def count(m):return int(m[g].sum())
    tail=d['tail']
    can=tail&d['reach']
    s=dict(n=int(g.sum()),no_meal=count(d['fed']==384),reached=count(can.any(1)),
           veto=count((can&(d['b']==4)&(d['a']!=4)).any(1)),
           harm=count((tail&(d['r']==2)&(d['a']==4)).any(1)))
    for cut in [1,16,64,160]:
        seen=tail&(d['p']>=cut)
        s[str(cut)]=[count(~seen.any(1)&~can.any(1)),count(seen.any(1)&~can.any(1))]
    return s
def main():
    allm={k:load(k) for k in ['learned','base','route']}
    l=allm['learned']
    report={}
    for k in ['base','route']:
        ref=allm[k]
        lost=ref['survive']&~l['survive']
        gained=~ref['survive']&l['survive']
        diff=first((l['a']!=ref['a'])&l['active']&ref['active'])
        assert (diff[lost]<384).all()
        idx=diff.clip(max=383)
        entry=dict(harmed_before_meal_split=int((lost&(diff<=l['fed'])&(l['h'][i,idx]>0)).sum()),lost=describe(l,lost),gained=describe(ref,gained),
                   first_divergence_before_first_meal=int((lost&(diff<=l['fed'])).sum()),
                   first_divergence_unseen=int((lost&(l['p'][i,idx]<16)).sum()),
                   first_divergence_food_reach=int((lost&l['reach'][i,idx]).sum()))
        report[k]=entry
    # Align on first meal; require an identical action prefix through that meal.
    a=allm['base']['a']
    same=first((a!=l['a'])|(a!=allm['route']['a']))>l['fed']
    group=same&(l['fed']<=287)
    for name,d in allm.items():
        win=(t>l['fed'][:,None])&(t<=l['fed'][:,None]+96)&(d['m']==1)&group[:,None]
        reach=(win&d['reach']).any(1)
        seen=(win&d['seen']).any(1)
        ate=(win&d['hit']).any(1)
        report[name+'_window']=[int(v.sum()) for v in (group,seen,reach,ate,seen&~reach,group&~seen&~reach,reach&~ate)]
    print(json.dumps(report,indent=1))
    (D/'attrition.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()

