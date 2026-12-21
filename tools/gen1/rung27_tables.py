from rung24_tables import report,row,header,pct,interval,dst,json,np
from rung25_sep import read,torch
def load(t):return np.load(dst/f'rung27_{t}.npz')['rows'].astype(float)
def stats(a):
    tp,fp,fn,tn=a
    return [pct((tp+fp)/sum(a)),pct(tp/(tp+fp)),pct(tp/(tp+fn))]
def extra():
    from sklearn.metrics import roc_auc_score,average_precision_score
    for b in (0,1):
        v=torch.load(cache/f'rung24base{b}.pt',weights_only=True,map_location='cpu')[:,256:].flatten(0,1)
        x=v[v[:,-6]>0];y=x[:,-5];s=x[:,80:89].std(1)
        print(b,roc_auc_score(y,s),average_precision_score(y,s))
def show(m):
    print('##',m,'일반 색 세계 · 도달, 생존과 기준 대비 변화(%p)')
    header('차단','씨앗','도달','생존','도달 차','생존 차','기관 켬 대비 도달','기관 켬 대비 생존')
    for b in (0,1):
        for s in (0,6,7):
            x=load(f'life{m}{b}{s}')
            a=report('color',x,load(f'life{m}{b}0'))
            d=report('color',x,load(f'life{m}0{s}'))
            row(b,s or '기준',*map(pct,a['score']),interval(a),interval(a,1),interval(d) if b else '—',interval(d,1) if b else '—')
    print()
    header('단서','차단','씨앗','기준','문 없이','자기','타인','자기−타인','자기−기준','자기−50','자기−문 없이')
    for law in ('color','mirror'):
        for b in (0,1):
            x=load(f'scene{m}{b}{law}').mean(0)
            for i in (0,1):
                own=x[:,3+2*i:4+2*i];other=x[:,4+2*i:5+2*i];old=x[:,1+i:2+i]
                row(law,b,i+6,*[pct(z.mean()) for z in (x[:,0],old,own,other)],*[interval(report('B',own,z)) for z in (other,x[:,:1],np.full_like(own,.5),old)])
    print()
    header('차단','씨앗','후보 열림','열림 중 재접촉','재접촉 포착','기준 열림','열림 중 재접촉','재접촉 포착','재접촉 밖 선택 일치')
    entries=[]
    for b in (0,1):
        for s in (6,7):
            a=json.loads((dst/f"rung27_ladder{'F' if m=='F' else ''}{b}{s}.json").read_text())
            row(b,s,*stats(a['live']),*stats(a['ref']['counts']),pct(1-a['ref']['rows'][0][10]))
            for j,k in enumerate(a['ref']['rows']):entries.append((b,s,j,k))
    print()
    header('차단','씨앗','재접촉','박','읽기 전후 선택 변화 %','흔적 차','연결 차','최대 점수 차','1·2위','타인 교체 변화 %','표본','자기−타인 정답 %p')
    for b,s,j,k in entries:row(b,s,j,k[0],pct(k[10]),*['%.4f'%v for v in k[11:15]],pct(k[15]),k[19],pct(k[20]-k[21]))
    print()
    header('차단','씨앗','재접촉',*[str(i)+' 점수 차 / 원래 1위 변경률 %' for i in range(9)])
    for b,s,j,k in entries:row(b,s,j,*['%.4f / '%k[1+i]+(pct(k[22+i][1]) if k[22+i][0] else '—') for i in range(9)])
    print()
if __name__=='__main__':
    from rung25_sep import cache
    import sys
    for m in sys.argv[1:]:
        if m=='check':extra()
        else:show(m)

    header("block","home","6","7","diff6","diff7")
    for b in (0,1):
        z=[load(f'switchF{b}{s}').reshape(-1,1) for s in (0,6,7)]
        row(b,*[pct(a.mean()) for a in z],*[interval(report('B',a,z[0])) for a in z[1:]])

