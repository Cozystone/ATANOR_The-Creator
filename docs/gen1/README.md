# 공식 1세대 · 2026-12-20

창업자 승인으로 기존 후보를 그대로 지정했다. 태그 atanor-gen1은 구현 커밋 11d85d84533e77f827f0509e27d77f54b70c6da6을 가리킨다. 이 문서와 후속 세계는 태그 밖에 둔다. [전체 식별 명세](../motor20/frozen.json)의 identity를 키 정렬, 공백 없는 JSON으로 직렬화한 SHA-256은 다음과 같다.

    7707eee3d4aa2115f4c1af7a5eee2a97e85ccdf70c4d4fa99ec575eade7dd18f

실행은 tools/motor20/cohort.py의 learned 모드, 원본 u600 체크포인트와 빈 추가 상태다. 외부 가중치 SHA-256은 9831cc81c1aaa4a6377966e86e4ca653c2e901975d01a1f078bc5564e98bc199. 체크포인트는 CORES에서 읽는다. 이전 후보 식별값은 사후 기록이며 이번에 공식화했다. revision이나 수동판은 1세대가 아니다.

[개발 및 해부](../motor20/AUDIT.md)에서 512개 방과 설계 변형 10종을 공개했다. 사람이 고른 색·밝기, 운동 관측 및 결과 유사도 가정은 그대로 남는다. [E12 독립 판독](https://github.com/Cozystone/ATANOR_BASIS/blob/ca5afc9/research/E12-motor-judgement.md)에서 2048곳 중 원본 920, 학습판 1045, 운동 효과 제거 931. 차이 +6.10%p [4.20,8.06]. 사전 봉인 해시 공개는 없었다. 이 수치는 색 세계에 한정한다.
