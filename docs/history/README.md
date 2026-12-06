# ATANOR · 발달 연구 (개발 저장소)

ATANOR는 눈·귀·입·몸을 가진 **하나의 계속되는 개체**가 자기 경험만으로 배우고, 그 경험을 다른 몸과 다른 날로 가져갈 수 있는지 연구한다. 최종 목표는 사람 곁에서 맥락을 기억하고, 사람처럼 말을 배우며, 기기를 옮겨도 이어지는 동료(RONATA, JARVIS 같은 동료)다.

지키는 원칙: 마음 안에 LLM·기호·라벨·계획기를 넣지 않는다. 보상은 몸의 온전함 `whole()` (1 − 평균 제곱 결핍) 하나뿐이다. 손으로 짠 행동 규칙을 넣지 않는다. 사전학습된 시각·언어 모델도 마음 안에 쓰지 않는다. 기억은 크기가 정해져 있다. 모든 시험은 기준을 먼저 등록하고 커밋한 뒤에 돌린다.

## 지금 어디에 있나 (2026-12-07)

| 이정표 | 상태 |
|---|---|
| RONATA J1–J4 (동료 관문) | 공식 0/4. J1 한 가지 행동은 봉인 씨앗에서 통과 |
| 하나의 마음 | OneBeing(기록 + 밤 + 움직이는 닻)을 안경 쪽 `being_core.py`로 옮김. 1단계 통과(차이 0.0). A→B→A는 하위 기준 하나로 미달 |
| 안경 위의 개체 | Rokid 안경에서 실제 생활 중. 눈 앱 v0.45(눈·미세 귀·입), 밤 학습, 메모리·열 퓨즈 |
| 언어 (현재 초점) | E0b 통과(미세 귀가 자음·모음·억양을 가려 들음). M0 통과(물리 성도 입: 안경에서 1초 소리를 34 ms에 렌더, Python 기준과 완전히 일치). E1a 미달(3시간 영상으로는 입모양을 앞서 예측하지 못함, 다음은 데이터) |
| 돌보미 목소리 | 대표님 목소리로 GPT-SoVITS 학습 완료. 세계 안의 소리로만 쓰고, 개체 안에는 넣지 않음 |

## 어디서 시작하나

| 목적 | 위치 |
|---|---|
| 다시 방향 잡기 (먼저 읽기) | [프로젝트 지도](atanor_os/PROJECT_MAP_1206.md) · [비전 재점검](atanor_os/VISION_CHECK_1206.md) |
| 비전과 로드맵 | [연구 로드맵](tools/creator/ROADMAP.md) · [RONATA](atanor_os/RONATA.md) |
| 언어 관문 (E0–I1, M0–) | [언어 집중](atanor_os/LANGUAGE_FOCUS_1207.md) |
| 본선: 삶을 넘는 한 파일 개체 | [바깥 고리 이론·원장](atanor_os/OUTER_LOOP_THEORY.md) · [OneBeing](tools/og_one.py) |
| 안경 위의 개체 | [생활 루프](glasses/glass_life.py) · [개체 코어](glasses/being_core.py) · [눈 앱](glasses/relay-android/glass-eye/) · [기기 설정](glasses/DEVICE_SETTINGS.md) · [욕구·몸](glasses/WANTS_BODY.md) |
| 봉인 씨앗 | [봉인 씨앗](atanor_os/SEALED_SEEDS_1206.md) · [검사기](tools/sealed.py) |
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
