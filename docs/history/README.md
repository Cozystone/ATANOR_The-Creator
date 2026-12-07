# ATANOR · 발달 연구 (개발 저장소)

ATANOR는 눈·귀·입·몸을 가진 **하나의 계속되는 개체**가 자기 경험만으로 배우고, 그 경험을 다른 몸과 다른 날로 가져갈 수 있는지 연구한다. 최종 목표는 사람 곁에서 맥락을 기억하고, 사람처럼 말을 배우며, 기기를 옮겨도 이어지는 동료(RONATA, JARVIS 같은 동료)다.

지키는 원칙: 마음 안에 LLM·기호·라벨·계획기를 넣지 않는다. 보상은 몸의 온전함 `whole()` (1 − 평균 제곱 결핍) 하나뿐이다. 손으로 짠 행동 규칙을 넣지 않는다. 사전학습된 시각·언어 모델도 마음 안에 쓰지 않는다. 기억은 크기가 정해져 있다. 모든 시험은 기준을 먼저 등록하고 커밋한 뒤에 돌린다.

## 지금 어디에 있나 (2026-12-08)

**지금 단계: 디버깅·통합 단계 D.** 성장 성적표(`glasses/report_card.py`)에서 안경 개체가 21번의 밤 동안 어느 척도로도 자라지 않은
것으로 나왔다(다음 장면 예측 = "아무것도 안 바뀜" 수준, 머리 회전 예측 = "늘 가만히" 수준). 새 기관을 더하기 전에 구조적 결함을
찾아 고치고, 본 적 없는 조각에서 "자란다"를 먼저 증명한다. 순서와 관문: [로드맵 재점검 12-08](atanor_os/ROADMAP_RECHECK_1208.md).

| 이정표 | 상태 |
|---|---|
| RONATA J1–J4 (동료 관문, 시뮬레이션) | 공식 3/4 (J1·J2·J4 통과, J3 9/12 미달) |
| 안경 위의 개체 | 매일 생활. 눈 앱 0.61(보이는 변화가 있을 때만 다시 그림), magno 시선, 중심와 조각 바로 세움, 밤 학습은 안경에서 numpy로 |
| 성장 (첫 관문) | **미달** - 21밤 무성장. 독립 코드 검토 중(`glasses/review_1208/`) |
| 스스로 표상을 배우는 시험들 | 미달 다수: 늦은 답 쓰기(J3), 모를 때 묻기(D6-dev2–4), 소리→사물(돌보미 세계), 주변시 요지(P1/P1b), 시선 학습 |
| 언어 | 귀·입·옹알이(M2b 통과), 첫 낱말은 시뮬레이션에서만 |

## 어디서 시작하나

| 목적 | 위치 |
|---|---|
| **지금의 순서와 관문 (먼저 읽기)** | [로드맵 재점검 12-08](atanor_os/ROADMAP_RECHECK_1208.md) |
| 모든 시험의 등록·결과 원장 | [바깥 고리 이론·원장](atanor_os/OUTER_LOOP_THEORY.md) |
| 손으로 넣은 부분 장부 (덜어낼 것) | [손 부품 장부](atanor_os/HAND_PARTS_LEDGER.md) |
| 동료 관문 | [RONATA](atanor_os/RONATA.md) · [봉인 씨앗](atanor_os/SEALED_SEEDS_1206.md) |
| 언어 | [언어 집중](atanor_os/LANGUAGE_FOCUS_1207.md) |
| 안경 위의 개체 (지금 기기에서 도는 코드) | [기기 코드 스냅숏](glasses/device_snapshot_1208/) · [하루](glasses/glass_day.py) · [밤 numpy](glasses/night_np_run.py) · [눈 앱](glasses/relay-android/glass-eye/) |
| 성장 성적표 | [report_card.py](glasses/report_card.py) |
| 보고서 (조사) | `reports/` - 눈의 생물학, 주변시야, 생물다움, 사물 가려내기 |
| 지난 지도·로드맵 (역사, 순서는 12-08이 우선) | [로드맵 J 이후](atanor_os/ROADMAP_AFTER_J_1207.md) · [프로젝트 지도](atanor_os/PROJECT_MAP_1206.md) · [비전 재점검](atanor_os/VISION_CHECK_1206.md) |
| 과거 계열 (방, Crafter, Minecraft, 노트북 몸) | [ATANOR OS 초기 안내](atanor_os/README.md) · `atanor_os/emerge/` |

## 점검하기

~~~sh
python -m tools.smoke_main          # 방 계열 본선 6가지 (GPU, 약 15초)
cd glasses && python check_one.py   # 안경 코어 = OneBeing (차이 0.0)
cd glasses && python check_ear.py   # 귀를 단 코어가 귀 없이 같음
python -m pytest tests -q           # 366개 (약 1분)
~~~

## 저장소 규칙

- 공개 저장소(ATANOR_The-Creator)는 `tools/creator/export.py`로만 내보낸다. `glasses/`(입 포팅 포함)와 LOKI·ASTRA·HARDWARE_VISION 문서는 공개하지 않는다.
- 모델 파일(`*.pt`)과 기기 사본(`glasses/home/`, `glasses/real_mem_work/`)은 git에 넣지 않는다.
- 안경 위의 `glass_life.py`는 PC 사본보다 오래된 판이다. PC 파일을 밀어 넣지 말고 기기에서 그 자리에서 고친다. 백업은 기기의 `~/atanor/backups/`, 복구 방법은 `glasses/restore_glasses.ps1`.
- 작업 트리는 둘만 남긴다: 주 저장소(`2026-09-13/shared-world-core`)와 이 개발 작업 트리(`atanor-os/dev-loop`). 지난 갈래들은 브랜치로 남아 있다.
