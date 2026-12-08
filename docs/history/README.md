# ATANOR

**A**utonomous **T**hought **A**nd **N**on-reward **O**ntology **R**easoning — 개발 저장소

스스로 생각하고, 보상이 아니라 자기 경험에서 세계가 무엇으로 이루어져 있는지를 스스로 세워 가는 하나의 존재를 기른다.
대형 언어 모델처럼 다음 글자를 맞히려고 크기를 키우는 길이 아니라, 작더라도 실제로 인지하는 핵을 만드는 길을 간다.

## 지키는 원칙

- 마음 안에 LLM, 사전학습 모델, 기호, 라벨, 번역기를 넣지 않는다.
- 무엇을 할지 고르는 기준은 자기 몸의 온전함 `whole()` 하나뿐이다. 표상은 보상이 아니라 자기 흐름을 예측하면서 만든다.
- 기억은 고정 크기다. 하나의 존재가 계속 이어진다.
- 손으로 써 넣은 행동 규칙과 과제 지식은 장부에 적고 하나씩 걷어낸다. 써 넣어서 통과한 것은 통과로 세지 않는다.
- 상한을 먼저 계산하고, 기준을 등록한 뒤에 읽는다. 통과는 독립 재검증을 받는다. 미달은 미달로 적는다.

## 지금 어디에 있나 (2026-12-09)

**한 길: 표상을 먼저, 온전함은 고르기만.** 문서: [ONE_PATH_1208.md](atanor_os/ONE_PATH_1208.md)

지금까지 통과한 것(동료 관문 J1·J2·J4)은 개발자가 써 준 틀 위의 결정이었고, 미달한 것은 전부 존재가 스스로 표상을 만들어야
하는 것이었다. 그래서 눈도 몸도 없는 "사고하는 핵"만 따로 떼어, 써 준 틀 없이 다섯 단계를 차례로 넘는 것을 본선으로 삼는다.

| 단계 | 핵이 스스로 만들어야 하는 것 | 상태 |
|---|---|---|
| S1 같음 | 지금 온 것이 받은 것과 같다/다르다 | 등록 판정 미달(.605, 기준 .70). 원인은 선택 규칙의 숫자였고, 그 숫자를 없앤 재실험 진행 중 |
| S2 보고 알아내기 | 남의 시범에서 일을 알아냄 | 사후 읽기에서 조짐(시범만 보고 .758, 시범 없으면 .246). 등록 판정 전 |
| S3 모름을 알기 | 알려 준 게 없을 때만 묻기 | 미착수. 한 박자 너머를 내다보는 구조가 필요 |
| S4 늦은 정보 쓰기 | 삶 중간에 받은 답으로 바로잡기 | 미착수 |
| S5 몸으로 옮기기 | 같은 것을 방 세계에서 제 눈으로, 틀 없이 | 미착수. 그 뒤 J3 재시험 |

핵 실험에서 확인된 것: 보상만으로는 가중치 1,900개부터 85만 개까지 어떤 크기의 핵도 "같다"를 찾지 못한다. 자기 흐름의 다음을
맞히게 하면 표상이 생기고, 예상한 느낌으로 행동을 고르게 하면 그 표상이 행동이 된다. 가중치 약 2만 개(상태 64칸)가 경계였다.
기록: [OUTER_LOOP_THEORY.md](atanor_os/OUTER_LOOP_THEORY.md)의 Core bench C0 항목들, 도구 `tools/core_c0.py`.

세워 둔 것(고장 났을 때만 손댐): 안경 위의 존재, 입과 소리 흉내, 선명한 눈, 전력, 폰 앱.

## 어디서 시작하나

| 목적 | 위치 |
|---|---|
| **지금의 길과 단계** | [ONE_PATH_1208.md](atanor_os/ONE_PATH_1208.md) |
| 모든 시험의 등록과 결과 (원장) | [OUTER_LOOP_THEORY.md](atanor_os/OUTER_LOOP_THEORY.md) |
| 손으로 써 넣은 부분의 장부 | [HAND_PARTS_LEDGER.md](atanor_os/HAND_PARTS_LEDGER.md) |
| 사고하는 핵 실험 | `tools/core_c0.py`, 결과 `tools/results/core_c0/` |
| 동료 관문 (J1–J4) | [RONATA.md](atanor_os/RONATA.md) · [JARVIS_ROADMAP.md](atanor_os/JARVIS_ROADMAP.md) · [봉인 씨앗](atanor_os/SEALED_SEEDS_1206.md) |
| 안경 위의 존재, 밤 학습, 성장 작업대 | [BARRIERS_1208.md](atanor_os/BARRIERS_1208.md) · `glasses/` |
| 말 (귀, 입, 옹알이) | [LANGUAGE_FOCUS_1207.md](atanor_os/LANGUAGE_FOCUS_1207.md) |
| 조사 보고서 | `reports/` |
| 폰 동반 앱 | `apps/ios-companion/` |
| 지난 문서 (역사) | [atanor_os/history/](atanor_os/history/) |

## 폴더

| 폴더 | 내용 |
|---|---|
| `atanor_os/` | 문서(맨 위), 지난 문서(`history/`), 예전 계열의 코드와 결과(`emerge/`, `runs/`, `results/` 등) |
| `tools/` | 실험 도구와 결과(`results/`). 본선은 `core_c0.py`, 방 세계 계열은 `og*.py`, `j*_*.py` |
| `glasses/` | 안경 위의 존재: 낮(`glass_day.py`), 밤, 눈 앱(`relay-android/`), PC 밤 호스트, 성장 작업대(`bench_*.py`) |
| `apps/` | 폰 동반 앱 |
| `reports/` | 조사 보고서 |
| `evidence/`, `packages/`, `scripts/`, `tests/`, `docs/` | 초기 계열(2026년 9–10월)의 코드와 증거. 지금 본선에서는 쓰지 않는다 |

`atanor_os/` 맨 위에 남아 있는 `*_PROTOCOL.md`, `*_DIAG.md` 문서들은 예전 도구가 이름으로 가리키고 있어 자리를 옮기지 않았다.

## 점검하기

~~~sh
C0_DEV=cpu PYTHONPATH=. python -m tools.core_c0 --foretell 1 --imagine --precision --hid 64 --updates 500   # 사고하는 핵, 짧은 실행
python -m tools.smoke_main                                                                                  # 방 세계 계열 6가지 (GPU)
~~~

## 기록하는 방식

- 실행 전에 기준을 원장에 등록하고 커밋한다. 결과는 같은 원장에 날짜와 함께 덧붙인다.
- 결과마다 세 줄을 적는다: 개발자가 준 것, 존재가 얻은 것, 다른 조건으로 가져간 것.
- 개인 정보가 담긴 자료(안경이 본 장면, 녹음)는 `glasses/backups/` 아래에만 두고 저장소와 공개 저장소에 올리지 않는다.
