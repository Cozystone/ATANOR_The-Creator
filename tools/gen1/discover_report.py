"""Paired world bootstrap. Terminal wiring is read at the last living action."""
from pathlib import Path
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parents[2]/'docs/gen1'
rng=np.random.default_rng(883794)
modes=['base','pair','self','sham']
def read(mode):
    data=[]
    for k in range(9920000,9920008):
        with np.load(root/f'discover{k}_{mode}.npz') as d:data.append(dict(d))
    return {k:np.concatenate([a[k] for a in data]) for k in data[0]}
def delta(d):
    vals,counts=np.unique(d,return_counts=True)
    sampled=rng.multinomial(len(d),counts/len(d),10000)@vals/len(d)
    lo,hi=np.percentile(sampled*100,[2.5,97.5])
    return f'{100*d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]'
def report():
    data=[read(m) for m in modes]
    c=data[2]
    t=np.arange(528)[None]
    start=c['end'][:,3,None]
    for rec in data:
        assert np.array_equal(rec['end'][:,3,None],start)
        if rec is data[1]:print('지정쌍의 유년기 이력 차이',np.any(rec['h'][:,:144,:4]!=c['h'][:,:144,:4],axis=(1,2)).sum())
        else:assert np.array_equal(rec['h'][:,:144,:4],c['h'][:,:144,:4])
    h=c['h']
    live=h[:,:,0].astype(bool)
    post=(t>=start)&live
    correct=h[:,:,5].astype(bool)&post
    wrong=~correct&post&h[:,:,4].astype(bool)
    moved=live&h[:,:,4].astype(bool)
    before=(moved&(t<start)).any(1)
    s=np.stack([v['end'][:,0] for v in data],1).astype(int)
    group=np.arange(len(h))%8
    print('## 809bb77 고정 후 판독\n')
    print('생존 마릿수와 후보의 짝 차이(%p, 세계 단위 재표집 1만 회). 정확은 마지막 생존 박자에 9개가 모두 복원된 수. 오수리는 변경 뒤 살아 있는 동안 한 번이라도 원래와 다른 보정을 했는데 전체 배선이 틀린 수. 부분 복원도 포함한다.\n')
    print('|조건|n|무보정|지정쌍|후보|시차 오류|후보−무보정|후보−지정쌍|후보−시차 오류|구제/손실|정확|오수리|')
    print('|---|'+'---:|'*11)
    for j,name in enumerate(['정상','몸통','3순환','목','손·전진','임의','동시','차단','변경 6종']):
        mask=group==j if j<8 else (group>0)&(group<7)
        y=s[mask]
        dif=y[:,2,None]-y
        final=correct[np.arange(len(h)),live.sum(1)-1]
        print('',name,len(y),*y.sum(0),*[delta(dif[:,k]) for k in [0,1,3]],f'{(dif[:,0]>0).sum()}/{(dif[:,0]<0).sum()}',final[mask].sum(),wrong[mask].any(1).sum(),'',sep='|')
    print()
    print('전체 중 변경 시점 전 보정',before.sum(),'정상군 전체 기간 보정',moved[group==0].any(1).sum())
    for m,d in zip(modes[2:],data[2:]):
        print(m,'감각 채택',d['use'].sum(),'상위 열',Counter(d['feature'][d['use']].tolist()).most_common(4))
    print()
    print('아래 시간은 완전 복원에 한 번이라도 성공한 사례에만 해당한다.')
    for j in range(1,7):
        mask=(group==j)&correct.any(1)
        if mask.any():print(j,'생존 중 한 번 이상 완전 복원',mask.sum(),'복원까지 조건부 중앙 박자',np.median((correct.argmax(1)-start[:,0])[mask]))
if __name__=='__main__':report()


