"""Measure restrictions imposed by passive coverage, separately from the repair estimator."""
from discover_report import np,read
def coverage():
    data=read('self')
    acts=data['h'][:,32:144,1]
    counts=np.eye(9,dtype=np.int32)[acts].sum(1)
    print('유년기 실제 명령 횟수 중앙값',np.median(counts,0).tolist())
    print('두 번 미만 사용한 개체 수',(counts<2).sum(0).tolist())
    wires=[]
    for seed in range(9920000,9920008):
        rng=np.random.default_rng(seed+320)
        t=rng.integers(160,225,512)
        assert np.array_equal(t,data['end'][(seed-9920000)*512:(seed-9919999)*512,3])
        for j in range(512):
            wires.append([[],[2,3],[1,2,3],[5,6],[1,4],rng.choice(9,2,replace=False),[2,3,5,6],[]][j%8])
    eligible=np.array([(v[w]>=2).all() for v,w in zip(counts,wires)])
    print('변경된 모든 선에 2회 이상 경험한 수 (조건 1~6)',eligible.reshape(-1,8).sum(0)[1:7].tolist())
    print('여기에 감각 채택까지 통과한 수', (eligible&data['use']).reshape(-1,8).sum(0)[1:7].tolist())
    baseline=read('base')
    for turn in (False,True):
        subset=np.array([j%8==5 and bool(set(w)&{2,3})==turn for j,w in enumerate(wires)])
        print('임의 교환 중 회전 포함',turn,'표본',subset.sum(),'무보정/후보 생존',int(baseline['end'][subset,0].sum()),int(data['end'][subset,0].sum()))
if __name__=='__main__':coverage()

