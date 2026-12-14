# Go2 in stages: one question at a time (registered 2026-12-14, before running)

Founder 12-14: "실험 환경 설정 좀 제안해 줘. 상대 개를 없애는 게 나을지도", then "그렇게 해".

Runs D and D2 mixed falls, collisions, another dog and mirrors together, so they were hard to read. Both were stopped early and kept
on record:
- D, at step 1,450: standing 19%, belly 48%, side 10%, back 22%; eye on the mirror self 5.8%.
- D2, at step 600: standing 4%, belly 38%, side 58%; mirror self 6.3%; other dog 5.5%.

A bug found while building stage 1: a line that set the other dog's random targets had been swallowed into a comment. It had no
effect on D or D2, because their other dog was driven by its own walker. It is fixed.

## Stage 1: alone, learning its own body (GO2_ALONE=1 GO2_RING=1 GO2_START=prone)
- **World:** no other dog. The being is born lying on its belly inside the ring of mirrors, with one green ball (0.15 kg) it can push.
- **Runs:** 3 fresh lives, SEED 0, 1 and 2, 8,000 steps each, one after another on the CPU.
- **Reads per life:**
  1. Own-act foresight: the magno foreteller's miss on the act taken. Mean over steps 7,000-8,000 vs mean over steps 0-500.
  2. Getting up: times it went from lying to standing (stand_ups), and its share of time standing. First half vs second half.
  3. Ball: times the ball moved more than 3 cm between logs (only the being can move it), and the ball's total path.
  4. Mirror: eye time on the mirror self, and act-specificity on the mirror self vs background. Stage 2 tests this properly.
- **Bars:** each holds if at least 2 of 3 lives show it.
  - FORESIGHT MET: miss at 7,000-8,000 ≤ 0.8 × miss at 0-500.
  - GETTING-UP MET: second-half stand_ups ≥ first-half stand_ups, AND second-half standing share > first-half standing share.
  - Ball and mirror: exploratory, no bar.
- **Ceiling checked:** in a 60-step smoke run it got itself up once, so standing up from the belly is reachable in this body.

## Stage 2: the mirror self vs a delayed self (to be built; run after stage 1)
- Copied from Bahrick & Watson 1985: five-month-olds tell live video of their legs from the same video delayed.
- A "ghost" Go2 of the being's own colour stands fixed in place and replays the being's own joint angles from 3 s earlier.
- It looks the same and moves the same, but is not contingent on its acts now.
- Question: does its act-specificity rate the mirror self above the ghost? Bars to be set before it runs.

## Stage 3: other beings, only after 1 and 2
The companion dog (scene_go2.Companion) comes back.

## Stage 1M: with a mother's hands (registered 12-14, before running; founder: "엄마가 아기 잡고 걸음마 해 주듯이", then "넘어졌으면 일어나는 법도 배울 수 있게 엄마가 일으켜 주고 그런 다양한 경험들", then "그렇게 시작해")
- **Same world as stage 1:** alone, born on its belly, mirror ring, ball. Plus scene_go2.Mother with MOTHER=2. She is a caregiver in the world. She gives no score.
- **What she does,** in spells of 5–15 s:
  - **hold** (after Zelazo 1972): lifts its trunk toward standing height and keeps it upright, capped at her share of its weight. Its legs stay its own.
  - **lead:** like hold, but she also pulls its leg targets toward a trot: ctrl = (1 − g)·own + g·hers, with g ≤ 0.5.
  - **help-up:** after 3 s on its side or back she rolls it back onto its belly. Early in life she then lifts it right up; later she only rolls it over.
  - **free:** she only watches.
- **How she changes with age:**
  - Free spells grow from none at birth to all of the time by 70% of life.
  - Her strength fades the same way.
  - The last 30% of every life is always free.
- **Checked before running,** with a babbling stand-in for the being, 90 s at each age:
  - age 0.1: standing 60–70%;
  - age 0.5: standing 31%, help-ups seen;
  - age 0.8: she is gone, and the babbler is on its back 56%.
- **Lives:** 3 fresh lives, SEED 0, 1 and 2, 8,000 steps each, run after stage 1 on the CPU.
- **Read on the LAST 30% of each life** (steps 5,600–8,000, she is gone), against the stage-1 life with the same seed:
  - standing share;
  - lying on its side or back share;
  - stand-ups.
- **Bar.** MOTHER MET needs both:
  - in at least 2 of 3 seed pairs, the 1M life stands MORE and lies on its side or back LESS;
  - the mean standing share is higher by at least 0.10.
  If one holds without the other, the result is PARTIAL. Otherwise it is NOT MET.

## Stage 2 (ghost): built, not yet run
The ghost is built (scene_go2.Ghost, GO2_GHOST=1) and checked: it replays the being's pose from 3 s before exactly. It runs after
stage 1M, with its bars registered before then.

## Amendment (12-14 14:45, before any stage-1 or 1M result; founder: "혼자 사는 거 너무 오래 하는 것 같은디 다들 좀 줄여 볼 수 없나")
- Lives are 4,000 steps, not 8,000. The first alone life was stopped at step 1,500 and is void.
- Stage 1 and 1M of the same seed run side by side, 3 CPU threads each, seed by seed.
- Her schedule is set as a share of the life, so it scales with the length.
- Reads and bars are unchanged. "Last 30%" is now steps 2,800–4,000.

## Amendment (12-14 ~15:00, before any result; founder: "둘 다 모습이 거의 비슷한데 엄마를 잘 만든 거 맞나")
The mother was too weak. In the first 300 steps of the 1M life she was acting (hold and lead spells were logged), but:
- under her hold it still tipped onto its side;
- her help-up got stuck: a righting torque of at most 30 N·m could not roll a 15 kg dog whose legs pushed back.

The fix:
- hold righting: 160·err − 15·ω (was 40·err − 4·ω);
- help-up: 220·err − 20·ω, and she unloads up to 60% of its weight while turning it; flat on its back, she picks a side to roll it to.

Re-checked with the babbling stand-in, 2 seeds per age:
- age 0.05: standing 68–73%, side or back 0%;
- age 0.3: standing 51–67%, side or back 2–4%;
- age 0.6: standing about 30%, 3 help-ups each.

Both lives of seed 0 were stopped at about 300 steps. They are void, and all pairs are restarted.

## The body first: whole-limb acts + righting reflex (registered 12-14, before running; founder: "아니 내가 보기엔 지금 엄마도 거의 유의미한 모습은 아닌 듯한디", then agreed: "그렇게 하자")
The alone/mother pairs were stopped at about 400 steps. Kept on record, seed 0:
- alone: standing 12%, on its back 81%;
- mother: standing 59%, side 24%, back 0%, the ball pushed 14 times.

The diagnosis was that the bottleneck is the being, not the mother:
- Its only acts moved one joint by 0.25 rad, so 12 joints never moved together.
- Nothing righted it.
- 4,000 steps is about 17 minutes.

Given now, per newborn evidence:
- **Whole-limb acts** (SYNERGY=1; scene_go2.SYNERGIES): extend or flex
  - each leg;
  - all four legs;
  - the front pair;
  - the rear pair;
  - one diagonal against the other.
  That is 8 synergies, ± each = 16 acts, alongside the single-joint acts.
  Newborn movement is whole-limb ('general movements', kicking) long before single joints.
- **Righting reflex** (RIGHTING=1; scene_go2.Righting): puppies right themselves from birth. The founder chose to give it.
  - Driven by trunk tilt and using only its own motors.
  - It fires past about 45° of tilt and lets go back on its belly.
  - On its back it tips to a side; on a side it rolls onto its belly; if stuck for 2 s it tries the other way.
  - Two first-version faults were found and fixed before any run:
    1. It fired at a small lean on its belly and kept the legs from standing.
    2. It froze half on its back.
  - Checked: from 25 random fallen poses, it righted 25 of 25 within 10 s (median 3 s).

Ceiling checked before running: one or two "all legs extend" acts take it from its belly to standing (trunk 0.16 → 0.23 m).
So standing is one good choice away.

**Lives:** alone, mirror ring, ball, born on its belly. 3 fresh lives, SEED 0, 1 and 2, 4,000 steps each.

**Reads:**
1. Standing share, first 30% vs last 30%.
2. Stand-ups.
3. Rightings.
4. Use of whole-limb vs single-joint acts over the life.
5. Own-act foresight: miss at 3,000–4,000 vs at 0–500.

**Bars** (each holds if at least 2 of 3 lives show it):
- STANDS MORE: the last-30% standing share is ≥ 0.25 AND above the first-30% share.
- FORESIGHT: miss at 3,000–4,000 ≤ 0.8 × miss at 0–500.

## Body-stage lives STOPPED early (12-14 ~15:40; founder: "지금 도는 애들은 좀 빨리 정리하자"), no verdict; the line moves to the wheeled G1 upper body
- seed 0, stopped at step 1350: standing first third 39%, last third 0%; belly last third 100%; stand-ups 3; rightings 116
- seed 1, stopped at step 1425: standing first third 53%, last third 0%; belly last third 100%; stand-ups 4; rightings 63
Both settled lying on their belly after ~500 steps: with whole-limb acts it stood often early by chance, then stayed where its
picture was most predictable. Reading: the being has no reason to stay up (curiosity only), so ANY body that needs balance meets
this wall; the Go2 shows it first. Walking rests until a want to reach things exists. Seed 2 never ran.
