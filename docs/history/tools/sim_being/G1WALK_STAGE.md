# Walking in a gait trainer, with the founder's avatar (registered 2026-12-14, before running)

Founder 12-14:
- "팔 좀 익숙한가? 걸음마 해 볼까? 이런 것처럼 보행기 달아서" (a photo of a harnessed gait trainer);
- "내가 조작할 수 있는 캐릭터 하나 넣어서 로블록스 아바타마냥 걸어 다닐 수 있게 해서 걔가 보며 배우고 나랑 상호작용하게".

## Body (scene_g1walk.py)
The same infant-body G1 as scene_g1d: Dex5 hands with touch, face, inner ear, newborn reflexes, muscle fatigue, a person's degrees
of freedom.
- It STANDS in a gait trainer:
  - the frame rolls on passive casters, so it moves only when its own feet push the floor;
  - a spring harness carries about a third of its weight and lets the trunk bob and sway;
  - it cannot fall.
- **Legs:** a person's walking ranges for all 6 joints of each leg, starting from a soft stand.
- **New whole-leg acts:** lift a leg, push a leg back, straighten both.
- No wheels and no stepping reflex (it fades by about 2 months).

Checked:
- standing: pelvis 0.79 m, feet on the floor, trunk upright, no warnings;
- the ceiling: alternately lifting and pushing the legs 16 times rolled the walker 1.76 m, so walking is reachable.

## World
The four-wall mirror room and the ball; no table, to leave room to walk.

## The founder's avatar
A simple person, kinematic but solid: it can push the ball and touch the being. The being sees it as 'other'. It is driven from the
MuJoCo window's keys (click the window first):
- W/S or ↑/↓: walk;
- A/D or ←/→: turn;
- Q: wave;
- E: both arms up;
- F: reach out;
- R: back to the start.

Checked: W W W A Q moved and turned it.

## The life
CARRY from practice_state_g1d_life.pt: the infant-body life, WITH its memory (388 + 256 glimpses).
- Settings: SCENE=g1walk, MIRROR_WALLS=4, INFANT=1, SYNERGY=1, ANCHOR=0.5, FOLLOW=0.25, SEED 12, 4,000 steps.
- Exploratory reads:
  - how far the walker travels, and how much of it in steps;
  - eye time on its own legs/body, its mirror self, and the avatar ('other');
  - own-effect and act-specificity on the avatar while the founder moves it vs when it stands;
  - foresight;
  - fatigue.

## Amendment 1 (12-14 ~18:25; founder: "얘 떨어짐. 어깨 쪽에 고리 있는데 그거 연결해 봐")
- **The first walking life sank and knelt.** The pelvis spring alone let it drop as its legs gave way. It was stopped.
- **Straps added**, as on a gait trainer: two spatial tendons from the walker's top bar to the G1's shoulder loops (eyebolts on top of
  each shoulder). They are ropes: slack while it stands (0.248 m at standing, limit 0.26), and they stop it sinking below
  standing height.
  - Checked with both legs made limp and buckled: pelvis 0.79 → 0.75 m, trunk upright, no warnings.
- **The tray moved to in front of the chest.** It had passed through the torso.
- The walking life restarts.

## Amendment 2 (12-14 ~18:30; founder: "쟤 시야를 가리는 판데기는 왜 있는 거야")
The walker's arm tray came from the founder's photo of a gait trainer. With the eye looking 30° down, it hid its legs and the
floor, which walking needs to see. It is removed, and the walking life restarts.

## Amendment 3 (12-14 ~18:45): teaching it to walk as parents do
Founder: "보행기를 달아 줘도 다리로 걸을 줄은 모르네. 설마 보행기를 운전하는 중은 아니지?", then "응. 부모가 아기 걸음마 가르치는 거 그대로
해 봐. 존재도 느낄 수 있고".

**Not driving.** It has no wheel acts. In 168 steps it used its legs 46 times, but walking needs an ordered alternation of lift,
swing, plant and push, which babbling among 177 acts almost never strings together, and it has no reason to go anywhere.

1. **Stepping rhythm as acts** (scene_g1walk.Rhythm): the spinal central pattern generator people keep for life. The newborn
   stepping reflex fades because the legs grow heavy (Thelen); toddlers learn to switch the rhythm on and shape it.
   - 8 acts: rhythm on, rhythm off, faster, slower, longer stride, shorter stride, veer left, veer right.
   - When on, it adds alternating hip swing, knee lift and ankle to the leg targets.
   - What it does to the world, the being must find out itself.
   - Checked: rhythm on, alone, moved the walker 1.77 m in 15 s.
2. **A parent teaching it** (scene_g1walk.Parent; a second figure, green; the founder's avatar stays as it was), doing only what
   parents do, in spells of 6–14 s:
   - **lead:** in front of it, holding both its hands. Soft connect constraints pull its wrists a little toward the parent, so it
     FEELS the hands (touch patches reached 1.0) and the pull in its arms, and follows.
   - **call:** a little way off in front, crouched, arms open, clapping.
   - **rest:** to the side, watching.
   - Leading fades with age: 60% of spells at birth, none by 80% of life.
   - Checked: leading with the rhythm off moved it 1.6 m in 10 s; no warnings.
   - No score, and nothing is told to it.
3. **Logged:** walker position, rhythm state and uses, parent spells.

185 acts in all. The walking life restarts: same carry, with its memory.

## Amendment 4 (12-14 ~18:50; founder: "내가 조작하는 존재 빼고 다시 시작해 줘")
The founder's avatar is removed (now only with AVATAR=1). The parent stays. The walking life restarts.

## Amendment 5 (12-14 ~19:00; founder: "이왕이면 g1처럼 생긴 애가 부모인 게 좋지 않나, 색깔 좀 다르게 하고")
The parent is now a full G1, tinted green. It is posed every 20 ms (kinematic, gravity-compensated) and is solid only at its hands, so it cannot push the walker by walking into it.
- lead: crouched in front, arms forward, holding both its hands.
- call: crouched further off, arms opening and closing.
- rest: standing at the side.
It steps its legs as it moves. The observer counts it as "other" (group 2).

Checked: no avatar; leading moved the walker 0.8 m in 10 s; hand touch 1.0; no warnings.

## Amendment 6 (12-14 ~19:10; founder: "걸음마 할 때는 거울 좀 빼 보자. 자꾸 막힌다")
The walking life runs with MIRROR_WALLS=0: no mirrors and no walls, an open floor with the parent kept within 3.65 m.

Checked: the rhythm alone rolled the walker 3.1 m in 10 s, with no warnings.

## Amendment 7 (12-14 ~19:20; founder: "공간 좀 밝게 해. 왤케 어두워")
The room is brighter:
- a stronger ceiling light plus a third fill light
- a brighter headlight
- a light grey-blue sky instead of black

Mean picture brightness went from about 60 to about 199 (of 255). The walking life restarts.

## Amendment 8 (12-14 ~19:35; founder: "애먼 데로 빠지거나 미끄러져 가거나 하는데")
Measured over 40 s of babbling with the rhythm off:
- Before: the walker drifted 0.52 m. The rhythm moved it 0.88 m in 10 s.
- After: the walker drifts 0.39 m. The rhythm moves it 0.77 m in 10 s. No warnings.

Most of the drift is its own leg pushes, since drift and walking scale together. Stronger resistance (150/40) cut drift to 0.14 m but walking fell to 0.22 m, so the mild setting was kept.

Changes:
- The walker casters now have rolling resistance: damping 60, frictionloss 12 (yaw 25/6). A stray nudge no longer sends it off; leg pushes still roll it.
- The soles grip: friction 1.5.
- The MuJoCo window now follows the walker, so it never leaves the view.

## Amendment 9 (12-14 ~20:10; founder: "이 방식이 정말 맞을까? 거의 발로 쓸며 밀기일 수도")
Measured with a gait probe (SIDE run, 10 s each). "Slide" = how far a loaded foot slid, as a share of the walker's travel.

| condition | travel | one foot down | foot lift | slide | legs carry |
|---|---|---|---|---|---|
| rhythm on, alone | 2.2 m | 82% | 2–3 cm | 22–26% | 65% |
| rhythm on, longer stride | 4.4 m | 85% | 4–5 cm | 18–24% | 64% |
| rhythm off, parent leading (before) | 0.65 m | 33% | ~1 cm | 44–82% | 49% |

**Verdict:**
- With its own rhythm it is mostly real stepping (alternating, feet lifted, legs bearing weight), with some scuffing.
- The parent's leading was mostly towing, as the founder suspected.

**Fixes to the parent:**
- It takes the hands only once settled in front of the child.
- It holds with a softer grip (solref 0.6).
- It gives way (backs off at 0.25 m/s) only while a foot of the child's is up. It does not tow.

| after the fix | travel | one foot down | foot lift |
|---|---|---|---|
| rhythm off, parent leading | 0.13 m (no towing) | — | — |
| rhythm on, parent leading | 1.0 m | 95% | 5 cm |

Planted-foot slide while led is still about 50%: holding hands slows it, so its feet scuff. Grippier soles were tried and rejected: at friction 3 the feet stuck and stepping stopped.

The life now logs `gait` every row: single-support share, mean lift, planted slide, travel, and travel while led. So "walking" is judged by stepping, not by distance. The walking life restarts.

## Amendment 10 (12-14 ~21:00): the rhythm takes real people's gait; the parent walks its legs (being walked)
Founder:
- "정석적으로 움직이는 npc 몸에 존재를 입혀서 어떤 느낌인지 직접 체감되는 학습이 나을 수도"
- "기존에 존재하는 생활 데이터들 있으면 그대로 갖고 와도 좋고. 몸 쓰는 법이니까"

**Data.** LAFAN1 motion capture (Ubisoft La Forge), retargeted to the G1 by Unitree. Two walking takes (walk1, subjects 1 and 2;
5.3 MB of CSV) came from the HF mirror lvhaidong/LAFAN1_Retargeting_Dataset, because Unitree's own repo is offline. They live in
robots/lafan1_g1/ and are gitignored. Licence CC BY-NC-ND 4.0: local, non-commercial use; nothing derived is committed.
`build_gait_template.py` averages 146 steady cycles (0.98 s per cycle, 1.13 m/s) into one 100-phase cycle of the 12 leg joints.

**Rhythm.** The stepping rhythm now plays that human cycle as whole leg poses, around the human mean pose. Its own 8 rhythm acts are
unchanged; stride scales the cycle, pace scales its rate. The sine rhythm is kept as GAIT=sine. The harness rest point is 6 cm
lower, so the legs still carry about 2/3 of its weight.

Gait probe, 10 s:

| rhythm | travel | one foot down | foot lift | slide | legs carry |
|---|---|---|---|---|---|
| sine, stride 0.36 | 4.0 m | 88% | 5 cm | 17–19% | 68% |
| human, stride 0.36 | 7.9 m | 80% | 9–10 cm | 5–7% | 67% |
| human, stride 0.36, parent leading | 7.8 m | 85% | — | 7–8% | 72% |

Not human-like yet: there is no double-support phase, and at a small stride (0.2) it still scuffs (27–32%).

**Being walked** (Thelen 1986; Ulrich 2001). During a lead spell (60% of spells at birth, none after 80% of life), the parent holds its
hands and also walks its legs through its own rhythm acts, as a hand guiding a hand:
- it switches the rhythm on and sets stride and pace;
- if the child picks an act that would change the rhythm, the parent holds the rhythm as set (logged as "held");
- it switches the rhythm off when it lets go;
- it gives way at the child's pace (up to 0.8 m/s) while a foot is up.

All its other acts stay its own. Check: a 10 s guided spell with random own acts walked 7.5 m with 82% single support and 7.6 cm
lift. When the parent let go, the rhythm went off.

**What to read at the end.** In the last 20% of life, with no guiding, compare with the earlier lives:
- does it switch the rhythm on itself, and keep it on?
- its gait (single support, lift, slide);
- its travel.

Logged per row: `guided` (acts the parent made through its channel, and holds) and `gait`. The walking life restarts.

## Amendment 11 (12-14 ~21:30): rehabilitation; a floor it cannot walk off
Founder:
- "재활 치료한다고 생각해. 지금은 걷는 게 다리를 움직이는 느낌이라면 균형 감각이라거나 주체적으로 보행 가능하게 하는 게 포인트"
- "바닥판 좀 넓혀야겠다 ... 지금 엄청 열심히 걸어서 맵 밖임"

Gait rehabilitation's three rules (body-weight-supported treadmill training; robotic gait training such as Lokomat):

**1. Assist-as-needed.** The parent helps only after the being tries. One of its own leg acts (a leg joint, a leg synergy, or a rhythm
act) earns about 2 s of help, in which the parent sets its rhythm to the human gait through its own rhythm acts and holds it. When the
being stops trying, the help stops: the parent switches off a rhythm that the parent switched on. A rhythm the being switched on
itself is left alone.

**2. Body-weight support fades.** Over 80% of life:
- the harness spring falls to 10% of its strength;
- the trunk's held stiffness (pitch, roll) falls to 25%, so it sways and must keep itself up;
- the shoulder straps stay, but only to catch a fall.

**3. Balance is read.** Each row logs:
- lean mean and max (deg);
- moments a strap caught it;
- support left;
- own_on: times it switched the rhythm on itself;
- own_on_s: seconds walked on its own rhythm;
- helped_s: seconds of help.

Check, 10 s each:
- tries on 30% of acts, during a lead spell: 10 s of help, 8.3 cm lift, 69% single support;
- late life (10% support, no parent): it leans 12.8° on average and hangs in the straps 39 of 40 moments. Balance is now the real
  task.

**Floor.** The open floor is 120 m across with 1 m tiles. The parent follows anywhere (was 3.65 m).

The walking life restarts. Its earlier learning in this body is not saved mid-life; the carry is again practice_state_g1d_life.pt.

## Amendment 12 (12-14 ~21:45; founder: "부모 g1 아바타 빼자")
The parent's G1 body is off (PARENT_BODY=1 brings it back). Help stays, bodiless, as a gait-training device gives it: in help spells (60% of spells at birth, none after 80% of life) it is assist-as-needed through its own rhythm acts, with no hands to hold.

Check: tries on 30% of acts gave 10 s of help, 7.9 m in 10 s, 79% single support. No parent body is in the model. The walking life restarts.

## Amendment 13 (12-14 ~22:20): no walker; standing mode as invisible strings (marionette)
Founder: "보행기가 걸리적거리며 팔이 걸리는 경우도 있고 ... 넘어져 있다가 보행 모드 하면 마리오네트 인형처럼 서 있는 자세로 보이지 않는 실이
잡아 자세 유지해 주는 느낌으로 자율성 좀 넓혀 보는 건 어떨까"

**Body.** WALKBASE=free (the default; WALKBASE=walker brings the gait trainer back). No walker, harness or straps: the G1 is free on
the floor and starts lying on its back.

**Two new acts of its own** (187 acts in all): "서기 모드 켜기" and "서기 모드 끄기".
- **On:** invisible strings (external force and torque on its torso) lift it from the floor to standing height (0.80 m above the
  soles, measured) and turn its trunk upright.
  - While it rises, the strings may carry all its weight.
  - Once it is up, they carry only a share of its weight (50%, fading to 15%) and their uprighting fades from 100% to 25% by 80% of
    life.
  - They never pull sideways: where it goes is its legs' doing.
- **Off:** the strings go slack, and it falls, sits or lies as its body does.

Help spells (assist-as-needed) first switch standing on for it, through its own act, and then the rhythm.

Check:

| test | result |
|---|---|
| lying, strings on | up in 3 s (torso 0.78 m, upright 0.99) |
| on + rhythm, full help | 2.1 m net in 10 s, 54% single support, 9 cm lift |
| on + rhythm, late-life help | upright 23 of 25 s, crouched (0.73 m), 76% single support, 10 drops below upright |
| strings off | it falls to the floor |

No warnings. The feet still slide (about 28% of path), and the torso path is much longer than the net travel because it sways: net
displacement is the read for walking.

Logged per row: `standing` (strings on, uses, help left, seconds on, seconds upright, falls). The walking life restarts.

## Amendment 14 (12-14 ~22:50; founder: "균형 잡는 걸 익히려면 ... 응 진행")
It now feels the soles: four pressure patches under each foot (heel and toe, inner and outer edge). Humans feel this from birth (plantar mechanoreceptors). The pressure is squashed over 1-400 N, since the soles carry body weight.

Check: standing on the strings, it bears its weight on both heels (0.73) and nothing on the toes, so it leans back. The sole reading shows that lean directly.

The walking life is not restarted yet: the founder asked whether the body itself (G1, child-sized) is right.
