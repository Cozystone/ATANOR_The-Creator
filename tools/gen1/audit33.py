"""Read-only world32 failure analysis. No model runs or new optimization."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parents[2]/'docs/gen1'
def data(tag):
    f=np.load(root/f'world32_eval{tag}.npz')['fresh']
    a=np.load(root/f'world32_contact{tag}.npz')['rows']
    assert np.array_equal(f[:,6],a[:,1]|a[:,2])
    return f,np.column_stack([f[:,3],a[:,0],a[:,1],a[:,2],f[:,6]])
def mix(s,k):
    rng=np.random.default_rng(32100000+1000*s+k+1033)
    two=rng.random(128)<.5
    color=rng.integers(0,3,128)==0
    one=rng.integers(1,4,128)==1
    return np.array([128,(color&one).sum(),(color&one&~two).sum()])
f,base=data('home')
rng=np.random.default_rng(33001)
print('# A | archived data only')
print()
print('|line|steps|N|color ×1|also 3 objects|min 1–50 %|previous %|last %|')
print('|---|---|---|---|---|---|---|---|')
tot=np.zeros(3,int)
for s in range(5):
    logs=json.loads((root/f'world32_train{s}.json').read_text())
    end=logs[-1]['step']
    n,a,b=v=np.sum([mix(s,k) for k in range(1,end+1)],0)
    tot+=v
    print(f"|{s}|{end}|{n}|{a} ({100*a/n:.2f}%)|{b} ({100*b/n:.2f}%)|{100*min(x['survive'] for x in logs[1:6]):.2f}|{100*logs[-2]['survive']:.2f}|{100*logs[-1]['survive']:.2f}|")
print()
print('Totals',*tot)
for j,law in enumerate(['color','place','time','noncolor','all']):
    m=f[:,0]==j if j<3 else f[:,0]>0 if j==3 else np.ones(len(f),bool)
    n=m.sum()
    W=rng.multinomial(n,np.full(n,1/n),size=4096)/n
    print(f'\n## {law} (n={n})\n')
    print('|line|survival|any contact|first|second or third|within three|')
    print('|---|---|---|---|---|---|')
    for tag in ['home',0,1,2,3,4]:
        x,v=data(tag)
        assert np.array_equal(x[:,:3],f[:,:3])
        lo,hi=np.quantile(100*(W@(v-base)[m]),[.025,.975],axis=0)
        print('|'+str(tag)+'|'+'|'.join(f'{a:.2f} [{b:+.2f},{c:+.2f}]' for a,b,c in zip(100*v[m].mean(0),lo,hi))+'|')
