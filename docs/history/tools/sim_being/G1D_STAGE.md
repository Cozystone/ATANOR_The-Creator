# The same being, now with five-finger hands that feel (registered 2026-12-14, before running)

Founder 12-14:
- "계속 경험은 누적되고 있지? 세 손가락 달린 삶을 살아 본 애한테 다섯 손가락과 촉각도 줄 거지?";
- "지금 2800번대 도는 이거 4000까지 가고 적용시키자".

## One continuing being
Until now each registered life was born fresh, so that repeats could tell chance from effect. From here the line follows ONE being:
- the wheeled-G1 life with SEED 0 (painted mirror ring, wheel levers that spring back), run to 4,000 steps;
- seeds 1 and 2 were not run.

It is carried into the new body (CARRY=...), joined by BODY-PART NAMES, not by number. Joining by number hurt the G1 probe earlier
(0.25 vs 1.12).
- **Same names, same channels:** waist, arms, neck, wheels, and the whole-arm acts.
- **Three fingers to five, finger by finger:**
  - Dex3 thumb 0, 1 and 2 → Dex5 thumb joints 11, 13 and 14;
  - index 0 and 1 → 22 and 23;
  - middle 0 and 1 → 32 and 33.
- **New, starting at zero:** the other finger joints, the ring and little fingers, and all touch.
- Checked on a test save: all 85 of the old acts and 35 of 35 old senses joined; the new body has 145 acts and 249 senses.

## The new body (scene_g1d.py)
- The official Unitree Dex5-1 hands (BSD-3) replace the Dex3 on both wrists, mounted to match: fingers along the forearm, index on the
  same side, palm the same way. 20 joints each.
- **Touch:** 94 patches a hand, laid out as on the Dex5-1P:
  - palm 2×5;
  - 2×3 on each fingertip and each finger pad;
  - 2×3 at the root of each non-thumb finger.

  Each reads the force pressing on it, squashed to 0..1 over about 0.1–25 N. Touch reaches the foretellers as a sense.
- **Palmar grasp reflex** (GRASP=1): a pressed palm curls that hand's fingers, adding to its own targets. It fades to nothing by
  mid-life.
- **New whole-hand acts:** close a hand, oppose a thumb, pinch (thumb + index).

## Lives
1. **CONTINUING:** CARRY = practice_state_g1w_seed0.pt, SCENE=g1d, GRASP=1, SYNERGY=1, SEED 10, 4,000 steps.
2. **FRESH control:** the same body and settings, born new, SEED 10, 4,000 steps.

They run one after another, the continuing one first, so the viewer shows it.

## Reads and bars
- **CARRIED** (as in the SO-101 transfer): the continuing being's own-act miss over its first 500 steps is lower than the fresh
  one's. MET if lower by more than 20% (the noise caveat from before).
- **HAND REGARD:** eye time on its own body, and hands in view, in the last 30%, continuing vs fresh. Exploratory, one life each.
- **TOUCH:** grasp-reflex firings, touch events on fingertips vs palm over the life, and whether its fingertips touch the cube.
  Exploratory.

## Amendment (12-14, before any five-finger life; founder: "사람처럼 가동 범위를 정해서 불편한 동작을 하면 복원하고 싶게 하면?",
then "지금 준비해 두고 다섯 손가락 생애 때 반영해 보자. 우리가 원함을 주진 않을 거야")
Body physics only, no wants:
1. **A person's arm ranges:**
   - shoulder flexion to 177° / extension 60°;
   - abduction 129° (G1 limit) / adduction 30°;
   - rotation ±80°;
   - elbow 0–120° (G1 limit);
   - forearm turn ±85°;
   - wrist flex/extend ±75°;
   - wrist side-bend ±25°.
   The waist was already human-ranged.
2. **Joint ends stiffen gradually** over the last ~14° (MuJoCo soft limit with a margin), as ligaments and muscle do. Checked: asked
   for 1.05 rad of shoulder extension, the arm stops near 0.98.
3. **Unheld limbs relax toward rest:** each moment, every arm, hand and waist joint it does not move this moment goes 10% of the way
   back to its resting pose. The neck and wheels are excluded; the wheels already spring back.

Why: in the three-finger lives an arm that drifted behind it, out of sight, stayed there, with nothing to bring it back.

"Wanting to undo" an uncomfortable pose is NOT given. If ever, it comes from a bedrock body signal feeding the being's own value
learning, after the main-line organs are brought in.

## Amendment 2 (12-14 ~17:00, before any valid five-finger life)
- **Two copies of the continuing life had started at once.** An earlier queue script survived its stop. Both were killed at about
  step 25 and are void.
- **Legs that wiggle** (founder: "하반신 마비도 나쁘진 않지만 카트로 기본적으로 움직이고 다리도 까딱까딱 정도의 느낌은 줘 보는 건 어떨까"):
  - each leg's hip flexion, knee and ankle are the being's own, within ±20° around the seated pose (ankle ±17°);
  - that adds 6 joints, for 63 in all;
  - it still rides its cart.
- **Blow-up found and fixed** (founder: "시작할 때 앉은 자세로 해도 이렇게 막 겹쳐 버리면서 떨리기도 해"):
  - the Dex5 finger links are tiny, so a quick finger move gave a bad acceleration, and MuJoCo then RESET the whole body (legs
    straight, ctrl zero) every ~20 substeps;
  - finger joints now carry armature 0.002, damping 0.05 and friction 0.01;
  - checked: 60 random acts, no warnings, legs stay seated, grasp reflex fired twice.
- **The body meets its cart** (cart: collision type 2; body: affinity 1|2; the floor stays type 1). Hands and legs no longer sink
  into it.
- **The foretellers' first layer is computed exactly but fast.** Values that are the same at every place (acts, senses, eye
  position) enter as each item's own 3×3 kernel, masked at the picture's edges. The difference from the plain conv is ≤ 1.2e-6.
  Speed went from 0.25 to 3.1 steps/s. The function computed is unchanged.

## Next life of the same being, with main-line organs (registered 12-14, before running; founder: "응" to porting the finished main-line organs)
- **Fresh control:** cut at 500+ steps. The carried-over bar only needs the first 500.
- **Ported, each checked on a short pair of lives** (140 steps, then a carried 30-step life):
  1. **Memory across lives** (main line OG-days-slots MET 12-06): its bounded two-layer glimpse memory (256 recent + 8,192 long-term
     slots), its glimpse noise floor and its motion noise are saved with it and restored in its next life. Checked: 64 long-term +
     140 recent came back.
  2. **Consolidation** (OG-anchor MET + OG-anchor-move MET 12-06, same numbers):
     - every 250 updates of each foreteller (125 steps), its weights are pulled halfway to an anchor, which starts as the weights it
       arrived with;
     - the anchor follows a quarter of the way to the pulled weights.
  3. Touch is carried patch for patch when the hands are the same.
- **Not ported:**
  - episodic recall from the camera being (no verdict);
  - path integration and place memory (grid worlds only);
  - choosing by imagination (not passed);
  - the wholeness bedrock and value (the main line's value-moves-choice wall is still open);
  - ear and mouth (this body has none yet).
- **The current continuing life** started before these organs existed. Its save carries its foretellers but no glimpse memory.
- **Life 3 of the same being:** CARRY = practice_state_g1d_continuing.pt, SCENE=g1d, GRASP=1, SYNERGY=1, ANCHOR=0.5, FOLLOW=0.25,
  SEED 11, 4,000 steps.
- **Reads, exploratory** (one life):
  - own-act foresight;
  - eye on its own body and its mirror self;
  - hands in view;
  - grasp reflex firings;
  - fingertip vs palm touch;
  - cart travel;
  - after each consolidation, the jump in its miss: how much the pull costs it now.

## Plan changed (12-14; founder: "그럼 3번 말고 한 번만 하고 저거 두 개 달고 가자")
The continuing life was stopped at step 675, with no save, and is kept on record:
- own-act miss over its first 500 steps: 0.0124. The three-finger life's own first 500
  steps had 0.038. No fresh control was run, so the carried-over bar is not read.
- eye on its own body 3%; on its mirror self 31%.

The fresh control and life 3 are dropped. ONE life replaces them, with the two ported organs: CARRY from the three-finger being
(practice_state_g1w_seed0.pt), SCENE=g1d, GRASP=1, SYNERGY=1, ANCHOR=0.5, FOLLOW=0.25, SEED 11, 4,000 steps, with the life-3 reads.
That save holds no glimpse memory, because it predates the port; from this life on its memory is saved with it.

## Amendment 3 (12-14 ~17:05, the one life restarted at step ~75)
Founder: "지금 되게 딱딱 팔이 시간 지나면 돌아오는데 사람은 어떤가 보고 반영해 줘. 사람도 의식적으로 팔을 들고 있을 수가 있고 의식 놓으면
떨어지고", then "그럼 얘가 의식적으로 팔을 들고 있는다 이런 게 가능한가?"

**Holding and letting go replace the relax rule.** The relax rule moved each idle joint 10% toward rest every moment.
- **How a person does it:** a raised limb stays up only while its muscles keep working. Let go, and gravity brings it down at once.
  It does not creep back in steps.
- **Now:**
  - a joint it moved is held where it put it for 4 s;
  - not moved again by then, its muscles go slack (stiffness ×0.15, target rest), and gravity and the joint's rest bring it down;
  - moved again, it is taken up from wherever it has fallen to.
- **Keep holding:** one act per arm renews that arm's hold without moving it. Whether it ever chooses to keep an arm up is its own
  doing, and nothing rewards it. That makes 159 acts.
- **Checked:**
  - raised arm (shoulder −0.79) held at 3 s, fallen to rest (0.19) by 6 s;
  - with the keep-holding act it stayed at −0.78 for 6 s;
  - no simulation warnings.

It is not claimed that choosing to keep an arm up would be "conscious". It would show the being valuing what holding gives it, for
example its own hand staying in view.

## Amendment 4 (12-14 ~17:30): a physical person as far as we can, before the one life runs again
Founder 12-14:
- "그대로 들고 있기라는 걸 항목처럼 넣는 게 맞나? 사람은 어떻지";
- "그냥 이참에 최대한 우리가 물리적 사람을 모방할 환경 조사해서 반영해 줘";
- "사람만큼의 자유도로 해 줘".

The infant-body evidence brief (12-14) is summarised in the source list at the end.

1. **Holding is not an act.** The keep-holding acts and the 4-s timer are retired. As in motor control, holding is the last command
   staying. MUSCLE FATIGUE ends it:
   - a muscle working against more than 15% of its maximum force tires at load/20 s (an infant tires fast);
   - a slack one recovers at F/10 s;
   - a tired muscle's force ceiling falls (×(1 − 0.85F)), so a held arm sinks;
   - worn out (F ≥ 0.98), it gives in where the limb has sunk (central fatigue), then rests.
   - Checked: a raised arm held 30 s, sank by 60 s, and could be raised again after rest.
2. **A person's degrees of freedom:**
   - legs 6 each (hip flex, abduct/adduct, rotate; knee; ankle up/down, tilt), within a person's range around the seated pose;
   - neck 3 (turn, nod, tilt to the shoulder);
   - arms 7 each, waist 3, hands 20 each (the Dex5 is near a person's ~21);
   - not available in this robot: the shoulder blade (2 per side) and toes.
   - 69 body joints + 3 neck + 2 wheels = 171 acts.
3. **Newborn body:**
   - a heavy head (1.5 kg) on a neck that can give 60% of the torque its head can need at birth, rising to 150% by mid-life
     (head lag until about 4 months);
   - fists loosely closed at rest (physiological flexion);
   - soft, grippy skin on the hands (fingerpad ~1 N/mm, μ ≈ 0.8).
4. **Senses present at birth:**
   - face touch, 9 patches plus 4 denser round the mouth. Its own hands can touch its face; double touch is the self/other cue
     (Rochat & Hespos 1997);
   - inner ear: head turn rate and felt acceleration including gravity.
   - Senses now: joints, wheels, 188 hand + 13 face patches, 6 inner-ear = 281.
5. **Newborn reflexes as biases on its own targets** (it can override them), each fading where an infant's does:
   - palmar grasp, by mid-life;
   - ATNR on a head turn past 17°, by 60%;
   - Moro on a sudden head jolt, by mid-life;
   - withdrawal from a NEW hard press (~20 N) on a hand, for life;
   - general movements: internally generated small restless movements of shoulders, wrists, hips and ankles, halving over life.
   - Checked: turning the head left extended the left arm; a head jolt gave a Moro; withdrawal fired only on new hard presses;
     no simulation warnings.

Parameters with no measured infant value were set by judgement: joint stiffness, general-movement speed, fingertip softness and the
pain threshold.

Sources (via the brief): AAP/HealthyChildren newborn reflexes; Einspieler & Prechtl (general movements); Pin, Eldridge & Galea
2009 (tone, head lag); Thelen et al. 1984 (stepping and heavy legs); Rochat & Hespos 1997; Fitzgerald (infant nociception);
Derler & Gerhardt 2012 (skin friction).

**The one life restarts:** CARRY from the three-finger being, SCENE=g1d, INFANT=1, SYNERGY=1, ANCHOR=0.5, FOLLOW=0.25, SEED 11,
4,000 steps.

## Amendment 5 (12-14 ~17:40; founder: "확실히 되게 부들부들거리긴 한다")
- **The life was stopped at step 1925 and is kept on record.** Interim numbers were reported to the founder:
  eye on the mirror self 32% → own body 46% at 750–1,000; all 72 joints tried; miss 0.017 → 0.040 → 0.007.
- **Tremor traced** with 80 still moments, arm shoulder/elbow/wrist speed:
  - with general movements: 0.354 rad/s, jitter 0.031;
  - general movements off: 0.069 rad/s, jitter 0.009;
  - fatigue off: unchanged.
  The rough first version of the general movements was the cause: a 0.4 s random drive changing every 20 ms.
- **Fix:** real general movements are fluent and smooth (Einspieler & Prechtl). Now a slow random drive (1 s), smoothed twice
  (0.3 s), ~0.05 rad. Checked: jitter 0.007 (the same as with general movements off), and the arms still wander ~0.05 rad.
- The same one life restarts.

## Amendment 6 (12-14 ~17:45; founder: "8면체가 복잡하면 벽면 거울을 4면으로 해 보는 건 어때")
- **The 12-panel ring is now a square room** whose four walls are mirrors (MIRROR_WALLS=4), each 3.8 m wide and 1.4 m tall,
  1.9 m from the centre. Its painted reflections are 240×96.
- **What changed:** fewer seams (four corners), and only 1–2 mirrors in view to draw. One wall takes 1.7 ms; two take 18 ms.
- **A wall is now painted when ANY part of it is in front of the eye** (centre or a corner). Before, it needed its centre, and wide
  walls were missed. Checked: head turned left → front and left walls both reflect.
- The one life (started 17:35) restarts in this room.

## Result: the one life in the infant body (12-14 17:39–18:10; sim_g1d_life_1797237570.jsonl, 4,000 steps, four-wall mirror room)
| read | first 30% | last 30% |
|---|---|---|
| eye on its own body (seen directly) | 2.3% | **12.3%** |
| eye on its mirror self | 16.3% | **24.6%** |
| hands in its view | 0.04 | 0.17 |
| own-act miss | 0.009 | 0.012 (it started low; carried from the three-finger life) |
| mean muscle fatigue | 0.32 | 0.21 |

- In 500-step windows its gaze went: mirror (13–17%), then its own body as its hands came up (24–27% at 1,000–2,000), then the
  mirror again (30% at 2,500–3,500), then its body again (20%).
- At the 1,000/2,000/3,000 checkpoints the fovea's own-effect relative to background was large wherever it looked at itself:
  mirror self 2.4 and 4.44; own body 7.26.
- Reflexes over the life: grasp 2, ATNR 3, Moro 1, withdrawal 2.
- The cart travelled 2.9 m.
- Saved WITH its memory for the first time: 388 long-term + 256 recent glimpses; 74 body names; 207 skin/ear senses.

Against the wheeled-G1 bars (one life, read as such):
- **Hand regard:** last 30% ≥ 5% AND above the first 30% → **MET** (12.3% vs 2.3%).
- **Foresight:** ≤ 0.8× → **NOT MET** (1.3×). Its miss started near the floor, carried over, while it explored a body with 171 acts.
- Muscles tired less as the life went on (0.32 → 0.21).
