# U600 body experiment

E9 (BASIS 83339b8) development replication. Five forced actions held 5 then default 15, sum of whole changes, death -2, sample SD > 1e-4, ties credited. One decision per room. Original nine-action histories replayed including actual neck actions. Five-choice scores are conditional on motor subset. Baseline recorded before transplant scoring. Diagnostic refits use even room indices only and never enter the animal.

No evaluator seed delivered. Use four fresh batches of 512 from a system seed drawn after implementation commit and before survival runs. All births, 384 steps. Paired percentile bootstrap 5000, require lower bound above zero vs both unchanged and cyclically mislabeled choices on survival and regret reduction. Preservation minimum -3 points plus existing path ablations. Not an externally sealed result. No parameter search on survival rooms.

## Follow-up registration

The first controller could issue repeated contact attempts at a distance. Test a second controller on fresh 4 × 512 births, new seed after commit, same thresholds and 2 ablations. Positive memories steer only, adverse encounters can also veto. Compare a cheaper last-outcome dictionary without inverse update or five-step tie breaker. Exploratory choice replay on the previous bank, then fresh forks starting 741200 if survival improves. This explicit visuomotor rule is not learned.

Secondary forecast audit on the second fork bank, registered during collection before inspecting its predictions. Evaluate observed five-beat felt sum (actual policy continuation, not repeated action). Compare pooled and per-action means to pooled plus 0.15 times the signed visual contact score of the actual action or the cyclically wrong one. Diagnostic only, no choice feedback. This subset conditions on subsequently being a discriminating state, not the entire population.

## 본체에서 무엇을 바꿨는가

복원 기준 8748546의 u600 가중치를 해시로 확인했다. MuJoCo 본체 move_in.roll의 실제 행동 선택 시점에 score를 붙인다. 생애마다 모든 추가 상태를 비우며, 현재 감각과 실제 이전 행동만 입력으로 받는다. 역할·물체 ID·좌표·분기 정답은 쓰지 않는다. 원본을 기본값으로 둔다.

1. body는 행동 후 5박의 felt 합을 지연 집계한다. 행동별 0의 가상 표본 8개를 더하고 평균을 빼서 작은 보정만 한다. 뒤따른 행동과 상황도 섞인 관측 평균이다.
2. memory는 몸의 변화가 큰 순간에 앞서 보였던 밝은 색과 실행 행동을 연결한다. 12칸에 저장하고 Genome afb0f46 experiments/independent4_final.py의 역활동 갱신과 정규화 오차 교정을 옮겼다. 원래 GRU와 가중치는 옮기지 않았다. 보이는 면적에 따라 직접 행동 점수를 보정한다.
3. guide는 위 방식에 시야와 목 각도에 따른 접근과 회피를 추가한다.
4. route에서는 유익한 기억으로 접촉을 강제하지 않는다. 기존 개체가 접촉하려는 시점을 존중하고, 접근 방향과 과거 해로운 접촉의 억제에 쓴다. 5박 평균은 개입할 때만 사용한다. 색 특징, 놀람 문턱, 방향-운동 대응, 접근과 회피는 사람이 정했다. 무엇을 좋아하거나 피할지는 경험으로 정한다. 기억이 닿는 거리까지 안다고 간주하면 아직 먼 대상에도 같은 행동을 반복할 수 있다. 두 버전은 회피 등도 달라 그 한 원인만 분리하지는 못한다.

## 첫 비교

3,840곳에서 한 번씩 90/120/155/180박에 분기했다. 살아 있고 다섯 결과가 갈린 1,300곳에서 엄밀한 공동 최고를 허용한 적중률은 무작위 38.38%, 원본 39.31%였다. 부동소수점 동률에 민감해 잃은 몫을 우선한다. 다섯 행동 중 선택이며 목까지 포함한 아홉 행동의 실제 선택률과 다르다.

|조건|적중률 %|잃은 몫|생존 수 / 2048|교환 생존 수|원본 대비 생존 차이 %p와 95% 구간|
|---|---:|---:|---:|---:|---|
|원본|39.31|0.8704|915|—|—|
|body|38.92|0.8658|913|823|−0.10 [−2.49,2.29]|
|memory|39.38|0.8477|624|448|−14.21 [−16.70,−11.82]|
|guide|45.62|0.7661|851|67|−3.13 [−5.67,−0.54]|

guide의 단기 판단은 나아져도 생존은 악화됐다. 먼 예측을 뺀 생존은 순서대로 2, 1, 2개체, 이전 순환 상태를 뺀 생존은 0, 0, 4개체다. 장기 기억을 모두 보존했다는 시험은 아니다. 교환은 아홉 점수를 한 칸씩 밀어 잘못 연결한다. 다섯 후보만 채점하면 접촉 보정이 목으로 빠질 수 있어 두 번째 비교에서 다섯 안의 교환도 병기한다.

기존 먼 예측기의 복사본만 같은 구조로 다시 맞춘 진단은 가르는 순간의 짝수 인덱스에서 20박 결과를 학습하고 홀수에서 측정했다. 잃은 몫은 원본 먼 예측 0.953, 선호 행동만 제공 1.070, 한 행동 무작위 제공 0.912, 다섯을 모두 제공 0.928이었다. 무작위 제공이 선호 행동만 주는 것보다 나았지만 전부 제공해도 원본 합산 0.927 수준이었다. 원래와 학습 목표가 다르고 훈련 자료도 작아 구조적 불가능이나 경험 편향 단독 원인을 입증하지 못한다.

## 두 번째 비교 결과

별도 3,840곳(741200~741209) 중 가르는 순간 1,327개. 다섯 후보의 최선 적중률은 기준 40.39%, route 46.27%, 교환 37.53%, 단순 기억 46.42%였다. 219회 선택 변경 중 126회 개선, 45회 악화, 48회 동률이다. 오차 1e−6 이내를 동률 처리해도 49.74→55.16%, 최선이 유일한 612곳에서는 28.59→38.40%다.

잃은 몫은 0.80960→0.74617, 교환 1.03433(다섯 안에서만 교환해도 동일), 단순 기억 0.74429. 쌍별 5천 회 재표집 감소량 95% 구간은 기준 대비 [0.02480,0.09897], 교환 대비 [0.22510,0.35297]. 단순 기억보다 낫다는 근거는 없다.

|조건|생존 수 / 2048|생존율 %|먹이/생애|피해/생애|
|---|---:|---:|---:|---:|
|기준|853|41.65|2.382|1.149|
|route|1177|57.47|4.440|0.722|
|행동 순환 교환|108|5.27|0.847|0.838|
|이전 사건 결과로 연결|835|40.77|3.268|1.059|
|단순 기억|1178|57.52|4.420|0.722|
|먼 예측 끔|94|4.59|0.349|0.122|
|본체 이전 상태 끔|9|0.44|0.108|0.081|

route는 기준 대비 +15.82%p [13.96,17.72], 374곳 구조, 50곳 손실. 교환 대비 +52.20%p [50.05,54.39]. 교환은 모터 배선도 파괴하는 가혹한 대조다. 추가 진단으로 같은 운동 규칙에 대상과 결과만 한 사건 어긋나게 한 경우(첫 사건은 기록하지 못함) 대비 +16.70%p [14.89,18.55]. 단순 기억 대비 −0.05%p [−0.59,0.49]. 단순판은 같은 시각 사전에 마지막 신체 반응만 저장하고 역활동 교정과 5박 보정을 함께 제거했다. 계산의 순이득을 둘로 분해하지 않았다. 구현은 공통 버퍼를 할당하므로 자원 절감은 미측정이다.

보조 판독에서 위 1,327개 이력의 실제 행동 뒤 5박 신체 변화 합을 관측 전 예측했다. 평균제곱오차는 통합 평균 0.67461, 행동별 평균 0.68282, 통합 평균에 기억 점수를 더하면 0.67166, 잘못 붙이면 0.67461. 기억의 감소량은 0.00296 [0.00260,0.00330]으로 작다. 이 추가 판독기는 실제 선택 점수와 다르며 전체 미래 인과 모델을 학습했다는 뜻은 아니다.

E9 수치상 선택·생존·최소 보존 기준을 만족했다. 평가자 봉인 없이 자체 난수로 한 개발 재현이며 고정 뇌 하나, 고정 색 역할, 단일 세계 종류에 한정한다. 역할 역전·타인 관찰·다른 옛 능력의 보존은 미확인이다.

## 재현

기존 복원 환경에서 CORES를 체크포인트 폴더로 지정하고 저장소 루트에서 다음을 실행한다. seed와 seed2는 커밋 후 각각 추출한 최초 시드다. 생존 JSON 행은 생존, 산 박자, 먹이, 피해, 선택 변경 수다. 최초 두 번째 수집 때 임시 폴더가 첫 수집 경로로 초기화되어 판독이 중단됐다. 첫 결과 CSV는 이미 저장돼 있었다. 둘째 파일 10개가 모두 새로 생성되고 1,327개가 집계된 뒤 별도 폴더로 분리하여 판독했다. 7ed5a3b부터 수집 경로를 분리한다.

~~~text
python tools/body20/forks.py
python tools/body20/diagnose.py
python tools/body20/live.py base body memory guide guidewrong bodywrong memorywrong
python tools/body20/live.py guide-far guide-history body-far body-history memory-far memory-history
python tools/body20/readout.py score
python tools/body20/route.py base route routewrong simple route-far route-history
python tools/body20/lag.py
python tools/body20/transfer.py
python tools/body20/transfer.py fresh collect
python tools/body20/forecast.py
python tools/body20/results.py
~~~

저장된 자료만 다시 집계하려면 readout.py를 인자 없이 실행하고 results.py를 실행한다.
