# ATANOR 작업 저장소

**A**utonomous **T**hought **A**nd **N**on-reward **O**ntology **R**easoning - 작은 신경망 하나를 처음부터 키워, 같은 존재가 자신의 경험으로
행동의 근거를 만들고, 유지하고, 세계가 반박하면 바꿀 수 있는지를 확인하는 연구.

이 저장소는 개발용이다. 바깥에 보이는 설명은 공개 저장소의 README이고, 그 원본은 [`tools/creator/README.md`](tools/creator/README.md)다.
공개 저장소는 `python tools/creator/export.py "메시지"`로 내보낸다(개인 정보와 기기 정보는 내보내기에서 걸러진다).

## 지금 볼 문서

| 문서 | 무엇 |
|---|---|
| [`atanor_os/FINAL_GATE_1210.md`](atanor_os/FINAL_GATE_1210.md) | 최종 관문: 낯선 세계에서의 독립 생애 시험. 여섯 조건, 전부 충족 |
| [`atanor_os/ROADMAP_1210.md`](atanor_os/ROADMAP_1210.md) | 이상까지의 여섯 단계 |
| [`atanor_os/OUTER_LOOP_THEORY.md`](atanor_os/OUTER_LOOP_THEORY.md) | 장부: 모든 등록과 판정 (끝부분이 가장 최근) |
| [`atanor_os/S5_ROOM_CORE_PLAN.md`](atanor_os/S5_ROOM_CORE_PLAN.md) | 방의 핵 설계와 상한 측정 |
| [`atanor_os/HAND_PARTS_LEDGER.md`](atanor_os/HAND_PARTS_LEDGER.md) | 손으로 준 부분의 장부 |
| [`tools/creator/PRINCIPLES.md`](tools/creator/PRINCIPLES.md) | 원칙 |
| [`reports/`](reports/) | 여러 분야 자료 조사 보고서 |

## 지금의 본선 (2026-12-10)

| 코드 | 무엇 |
|---|---|
| `tools/core_c0.py`, `core_s2_read.py`, `core_s4.py` | 몸 없는 시험장 (가중치 26,841) |
| `tools/s5_room_core.py` | 방의 핵 (가중치 325,544): 성장과 판독 |
| `tools/s5_ceilings.py`, `s5_conditions.py`, `s5_mind_card.py` | 방의 상한과 바닥, 26개 조건 판독, 좁아짐 진단 |
| `tools/s5_chain.py`, `tools/keep_awake.ps1` | 등록한 관문으로 다음 실행을 잇기, 실행 중 PC 깨워 두기 |

세워 둔 것(고장 났을 때만 손댄다): 안경 위의 존재(`glasses/`), 소리와 입, 폰·워치 연동(`apps/`).

## 일하는 규칙

기준은 실행 전에 장부에 등록하고 커밋한다. 상한을 먼저 잰다. 한 번에 하나만 바꾼다. 통과는 독립 재검을 거친다. 미달과 실수를 그대로
적는다. 매 결과에 세 줄(개발자가 준 것 / 존재가 얻은 것 / 남은 것)과, 최종 관문의 여섯 조건 가운데 어디가 움직였는지를 적는다.
