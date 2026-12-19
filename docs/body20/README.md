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
