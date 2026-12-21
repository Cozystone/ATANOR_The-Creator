from rung23_stats import report
from assay import dst, np,json
def load(t):return np.load(dst/f'rung24_{t}.npz')['rows'].astype(float)
def pct(x):return '%.2f'%(x*100)
def interval(d,i=0):
    lo,hi=d['interval'][:,i]
    return f"{pct(d['delta'][i])} [{pct(lo)}, {pct(hi)}]"
def row(*items):print('| '+' | '.join(map(str,items))+' |')
def header(*items):row(*items);row(*['---']*len(items))
def main():
    print('## 일반 색 세계 · 도달/생존 %와 같은 기관 조건의 기준 대비 차이(%p, 짝 95% 구간)')
    header('판','기관 차단','씨앗','도달','생존','도달 차','생존 차')
    for m in 'AB':
        for b in (0,1):
            base=load(f'life{m}{b}0')
            for i in (0,6,7):
                a=load(f'life{m}{b}{i}')
                d=report('color',a,base)
                row(m,b,i or '기준',*map(pct,d['score']),interval(d),interval(d,1))
    print('## B 시험 · 자기, 남의 기록, 기존 읽기와 비교')
    header('판','기관 차단','씨앗','단서','기준','이전 읽기','자기','남','자기−남','자기−50%','자기−기준','자기−이전')
    for m in 'AB':
        for b in (0,1):
            for law in ('color','mirror'):
                a=load(f'scene{m}{b}{law}').mean(0)
                for i in range(2):
                    own=a[:,3+2*i:4+2*i]
                    prev=a[:,1+i:2+i]
                    other=a[:,4+2*i:5+2*i]
                    row(m,b,i+6,law,*[pct(v.mean()) for v in (a[:,0],prev,own,other)],*[interval(report('B',own,v)) for v in (other,np.full_like(own,.5),a[:,:1],prev)])
    print('## 동일 상태 사다리 · 기록 일치 1, 불일치 0. 선택은 %')
    header('판','차단','씨앗','일치','박','켜기 전후 변경','기록 차','연결 차','점수 최대 차','1·2위','자기·남 선택 변경','접촉 표본','자기−남 정답%p')
    entries=[]
    for m in ('old','A','B'):
        for b in (0,1):
            for i,parts in enumerate(json.loads((dst/f'rung24_{m}{b}.json').read_text())):
                for j,k in enumerate(parts):
                    row(m,b,i+6,j,k[0],pct(k[10]),*['%.4f'%v for v in k[11:15]],pct(k[15]),k[19],pct(k[20]-k[21]))
                    entries.append((m,b,i+6,j,k))
    print('## 아홉 행동 · 위는 점수 절대 이동 평균, 아래는 해당 행동이 원래 1등이던 박에서 선택 변경 %')
    for change in (False,True):
        header('판','차단','씨앗','일치',*range(9))
        for m,b,i,j,k in entries:
            row(m,b,i,j,*[(pct(k[22+a][1]) if k[22+a][0] else '—') if change else '%.4f'%k[1+a] for a in range(9)])
    print('## 별도 네 법칙 진단 · % / 두 초기값. 일반 B와 다른 표본')
    header('법칙','열쇠','기관 차단','검증 세계','정보','직접 맞춤','재접촉 일치 (건수)','기준','기존','A','B')
    for law in ('color','place','time','timed','order'):
        for h in (0,1):
            for b in (0,1):
                file=np.load(dst/f'rung24_probe_{law}{h}{b}.npz')
                z=file['rows'];a=z.mean((0,1));n,c=file['rates'][h]
                row(law,['중심','순환'][h],b,len(z),pct(a[1]),pct(a[2])+'/'+pct(a[3]),f'{pct(c/n)} ({n})' if n else '—',pct(a[0]),*[pct(a[i])+'/'+pct(a[i+2]) for i in (4,8,12)])
if __name__=='__main__':main()

