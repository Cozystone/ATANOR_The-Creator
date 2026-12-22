import sys
from pair34_stats import *
import pandas as pd
def read(t):return pd.read_csv(root/f'path38_{t}.csv')
ts=['X'+str(i) for i in range(5)]
x=pd.concat([read(t) for t in ts],ignore_index=True)
assert x.cat.value_counts().to_dict()==dict(repeat=660,switch=524,death=343,timeout=80)
r=x[x.cat=='repeat']
def groups():
    yield 'all',x
    for j,v in x.groupby('role'):yield f'role{j}',v
    for (l,n,j),v in x.groupby(['law','two','role']):yield f'law{l} n{3-n} role{j}',v
    for t,v in x.groupby('tag'):yield t,v
table('group|n|same|other|death|end|same given next %|mean integrity change')
for t,v in groups():
    a=[sum(v.cat==s) for s in ['repeat','switch','death','timeout']]
    row(t,len(v),*[f'{k} ({fmt(k/len(v))}%)' for k in a],fmt(a[0]/sum(a[:2])),round(v.delta.mean(),4))
table('radius m|stay|leave and return|leave and end away')
for radius in [.25,.5,1,1.2]:
    row(radius,sum(r.maxaway<=radius),sum((r.maxaway>radius)&(r.final<=radius)),sum(r.final>radius))
table('group|repeats|same position|median relocation|median excursion|median final distance|far 1|far 2|delta|lower %|margin delta|next good %|role changed %')
for t,v in groups():
    b=v[v.cat=='repeat']
    if not len(b):continue
    a=b.second-b['first']
    row(t,len(b),sum(b['shift']==0),*np.round([b['shift'].median(),b.maxaway.median(),b.final.median(),b['first'].mean(),b.second.mean(),a.mean(),100*(a<0).mean(),(b.margin2-b.margin).mean(),100*b.correct2.mean(),100*(b.role!=b.role2).mean()],4))
b=r[r.chain>=3]
print('\nThree consecutive contacts',len(b),b[['first','second','third']].mean().round(4).tolist(),'strictly falling',sum((b['first']>b.second)&(b.second>b.third)))
table('sample|n|gap|distance|turn rad|L / R count|forward %|wall / forward %|box / forward %|touch / forward %|distance / forward|same closer %|same better aligned %|initial other distance|min other distance')
for t,v in [('X',x),('home',read('home')),('learn',read('learn'))]:
    for name,b in v.groupby('cat'):
        row(t+name,len(b),round(b.gap.mean(),2),round(b.travel.mean(),3),round(b.turn.mean(),3),f'{b.left.sum()} / {b.right.sum()}',fmt(b.fw.sum()/b.n.sum()),*[fmt(b[k].sum()/b.fw.sum()) for k in ['wall','box','touch']],round(b.fd.sum()/b.fw.sum(),4),fmt(b.same0<b.other0),fmt(b.sameAngle<b.otherAngle),round(b.other0.mean(),2),round(b.otherMin.mean(),2))
table('setup|cases|same % given next|death %')
for t,v in [('all',x),('harm',x[x.role==2]),('neutral',x[x.role==1]),('learn',read('learn'))]:
    for close in [True,False]:
        for aligned in [True,False]:
            b=v[((v.same0<v.other0)==close)&((v.sameAngle<v.otherAngle)==aligned)]
            if len(b):row(f'{t} nearer={close} aligned={aligned}',len(b),fmt(b[b.cat.isin(['repeat','switch'])].cat=='repeat'),fmt(b.cat=='death'))
for name,ls in [('X',ts),('home',['home']),('learn',['learn'])]:
    a=np.concatenate([np.load(root/f'path38_count{t}.npy') for t in ls])
    print('\nContacts/384 beats',name,'mean',a.mean().round(3),'median',np.median(a),'at least 20 %',fmt(a>=20))
if __name__=='__main__' and 'long' in sys.argv:
    table('group|end|walk/beat|forward %|walk/forward|collision/forward %|wall %|box %|touch %|walk on collision|walk free|consecutive forward %|turn/beat|contacts/100')
    for t,ls in [('home',['home']),('0',['0'+str(j) for j in range(5)]),('X',ts)]:
        for i,a in enumerate(sum(np.load(root/f'path38_L{k}.npy').sum(1) for k in ls)):
            n,f,d,fd,c,cd,w,b,touch,run,turn,h=a
            row(t,384*(i+1),*np.round([d/n,100*f/n,fd/f,100*c/f,100*w/f,100*b/f,100*touch/f,cd/c,(fd-cd)/(f-c),100*run/f,turn/n,100*h/n],4))
