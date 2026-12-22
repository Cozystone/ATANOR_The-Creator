from pair34_stats import *
import pandas as pd
import sys
def read(t):return pd.read_csv(root/f'swap39_{t}.csv')
def groups():
    for t in ['home','home_bare','X','X_bare','learn']:
        ts=['X'+str(i)+t[1:] for i in range(5)] if t[0]=='X' else [t]
        yield t,ts,pd.concat([read(s) for s in ts],ignore_index=True)
def choice(t,d):
    a,b=d.chosen,d.swap
    v=((a==d.fail)|(a==d.alt))&((b==d.fail)|(b==d.alt))
    s=d[d.deg>0]
    h=sum((s[k]==s.fail).sum() for k in ('left','right'))
    j=sum((s[k]==s.alt).sum() for k in ('left','right'))
    both=((s.left==s.fail)|(s.left==s.alt))&((s.right==s.fail)|(s.right==s.alt))
    single=lambda k:fmt((d[k][d[k]>=0]==d.fail[d[k]>=0]))
    row(t,len(d),sum(v),fmt(a[v]==b[v]),fmt(a[v]!=b[v]),sum(v&(a==b)&(a==d.fail)),sum(v&(a==b)&(a==d.alt)),single('chosen'),single('swap'),len(s),h,j,2*len(s)-h-j,fmt(h/(h+j)),sum(both),fmt(np.r_[s.left[both]==s.fail[both],s.right[both]==s.fail[both]]))
def table1():
    table('line|miss|paired|identity|position|both failed ID|both alternative|base repeat / all hits|swap repeat / all hits|symmetric cases|repeat|alt|neither|repeat %|both mirrors valid|repeat % balanced')
    for t,ts,d in groups():
        choice(t,d)
        for r in [1,2]:choice(t+' role'+str(r),d[d.role==r])
        choice(t+' color',d[d.law==0])
        choice(t+' color harm',d[(d.law==0)&(d.role==2)])
        choice(t+' front',d[d.deg==30])
        choice(t+' two',d[d.n==2])
        for s in ts:
            if len(ts)>1:choice(s,read(s))
def traces(t):
    z=np.load(root/f'swap39_{t}.npz')
    i,j=z['rows'].T.astype(int);d=read(t).set_index('world').loc[i]
    col=z['colors']
    delta=col[i,d.fail]-col[i,d.alt]
    q=z['q'];p=pd.DataFrame(q,columns=['center','dist','seen','action','far','margin','energy','neck','pitch'])
    p['same']=p.center.values==d.fail.values
    p['invisible']=p.seen.groupby(i).cumsum()==0
    p['frame']=j;p['world']=i;p['tag']=t;p['role']=d.role.values;p['law']=d.law.values
    h=z['h'].astype(float)
    p['correct']=np.nan
    # out-of-world linear decoding per lineage, one fit per delay band, equal weight per world.
    for lo,hi in [(1,1),(2,4),(5,8),(9,16),(17,24),(25,32),(33,48),(49,96)]:
        use=(j>=lo)&(j<=hi)
        for k in range(5):
            train=use&(i%5!=k);test=use&(i%5==k)
            if not test.any() or train.sum()<10:continue
            x=h[train];wt=1/np.bincount(i[train])[i[train]]
            mu=np.average(x,axis=0,weights=wt);x=x-mu
            y=delta[train];y=y-np.average(y,axis=0,weights=wt)
            gram=x.T*wt
            beta=np.linalg.solve(gram@x+np.eye(128),gram@y)
            p.loc[test,'correct']=(((h[test]-mu)@beta*delta[test]).sum(1)>0).astype(float)
    return p
def probe():
    for t,ts,d in groups():
        if t=='learn':continue
        p=pd.concat([traces(s) for s in ts],ignore_index=True)
        print('\n##',t)
        table('delay|world-lineages|decoder|unseen since respawn n|unseen decoder')
        for a,b in [(1,1),(2,4),(5,8),(9,16),(17,24),(25,32),(33,48),(49,96)]:
            v=p[p.frame.between(a,b)]
            acc=lambda z:z.groupby(['tag','world']).correct.mean().dropna()
            u=acc(v);w=acc(v[v.invisible])
            row(f'{a}-{b}',len(u),fmt(u),len(w),fmt(w))
        v=p[(p.dist<np.inf)&p.action.isin([1,2,3])]
        table('approach|same n|other n|same far|other far|delta|same margin|other margin|forward % same|forward % other|same dist|other dist')
        for lab,s in [('all',v),('harm',v[v.role==2]),('neutral',v[v.role==1]),('color',v[v.law==0]),('color harm',v[(v.law==0)&(v.role==2)]),('forward',v[v.action==1]),('turn',v[v.action!=1])]:
            x=s[s.same];y=s[~s.same]
            row(lab,len(x),len(y),*np.round([x.far.mean(),y.far.mean(),x.far.mean()-y.far.mean(),x.margin.mean(),y.margin.mean(),100*(x.action==1).mean(),100*(y.action==1).mean(),x.dist.mean(),y.dist.mean()],4))

if __name__=='__main__':
    for a in sys.argv[1:]:dict(choice=table1,probe=probe)[a]()
