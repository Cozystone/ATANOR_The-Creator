# ATANOR · 발달 연구

ATANOR는 눈·귀·몸을 가진 한 개체가 자기 행동의 결과를 배우고, 낯선 문제에 이전 삶의 경험을 가져갈 수 있는지 연구한다. 장기 목표는 다른 기기로 옮겨도 기억과 판단의 맥락을 이어 가는 개인용 연구 동반자다.

**현재 이정표는 말 없는 문제 해결자다.** 낯선 상황에서 개체가 스스로 무엇을 확인하는지, 그 결과를 다음 행동에 어떻게 쓰는지 본다. 경험이 통하는 상황에서는 시행착오 감소를 재고, 탐색이 필요한 상황에서는 어떤 행동이 새 정보를 열었는지 기록한다.

150문제를 산 네 개체의 HS1에서 처음 듣는 소리 쌍의 둘째 선택은 어린 시점 64/128, 성장 후 65/128이었다. 짧은 지연으로 양육한 DC1의 독립 세 계통에서는 짧은 지연에서 25/48 → 26/48, 긴 지연에서 24/48 → 24/48이었다. 이 조건에서 여러 개체에 걸친 발달 이득은 확인되지 않았다. [DC1 원자료](tools/results/dc1/)

**RONATA**는 ATANOR에서 JARVIS 같은 동료를 목표로 개발하는 계열이다. 현재 능력과 다음 관문은 [RONATA 로드맵](atanor_os/RONATA.md)에서 읽을 수 있다.

## 어디서 시작하나

| 목적 | 위치 |
|---|---|
| 비전, 다섯 관문, 지금의 개발 순서 | [연구 로드맵](tools/creator/ROADMAP.md) |
| 현재 실험의 근거와 한계 | [연구 보고](atanor_os/ASTRA_RESULTS_2026-11-30.md) · [등록·판정 원장](atanor_os/WORLD_A_PROTOCOL.md) |
| 몸과 마음의 실제 구현 | [몸 계약](atanor_os/emerge/body_contract.py) · [선택과 학습](atanor_os/emerge/mind.py) |
| 실험·원자료·채점 | [실험 도구](tools/) · [DC1 원자료](tools/results/dc1/) · [독립 장치 ND1](tools/results/nd1/) |
| 실제 공간에서의 생활 | [자유 생활 기록](atanor_os/FREE_LIFE_S3E.md) · [공간 뷰어](http://localhost:8769/) · [속 상태](http://localhost:8777/) |
| 초기 구현과 과거 계열 | [ATANOR OS 초기 연구 안내](atanor_os/README.md) |
| 기기 이동과 생애 보존 | [하드웨어 비전](atanor_os/HARDWARE_VISION_1129.md) · [개체 보존·복원 코드](tools/native_being.py) |

## 저장된 결과 읽기

개발 저장소 루트에서 아래 명령을 실행한다. 표준 Python만 사용하며 새 삶을 실행하지 않는다. 결과의 young과 adult는 같은 계통의 어린 시점과 성장 후다. replication_passed가 null이면 독립 계통 결과가 아직 모두 모이지 않았다.

~~~sh
python -m tools.dc1_read
~~~

뷰어 링크는 해당 PC에서 서비스가 실행될 때 열린다. 실제 삶을 이어 돌릴 때는 개체의 몸·마음·생애와 붙인 기관까지 담은 체크포인트가 필요하다. 구현이나 결과를 바꾼 실험은 원장에 조건과 씨앗을 먼저 남기고 결과를 같은 절에 기록한다. 공개용 문서는 [배포 원본](tools/creator/README.md)에서 관리한다.
