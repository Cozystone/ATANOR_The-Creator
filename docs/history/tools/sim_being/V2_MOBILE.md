# V2: the mobile paradigm - does it find that its own foot moves something out there? (registered 2026-12-14, before any read)

Founder 12-14: "물리 법칙이나 인과 관계도 배울 수 있으려나", then "준비해".

Rovee-Collier's mobile paradigm is the classic test of an infant finding that its own act causes an event. A 3-month-old's ankle is
tied to an overhead mobile by a ribbon. Within minutes the tied leg kicks at least 1.5 times as often as at baseline. A yoked infant,
whose mobile moves just as much but on its own, does not.

## World (scene_mobile.py, SCENE=mobile)

- **Body.** The seated infant G1 of scene_g1d: same body, senses and reflexes, no table, MIRROR_WALLS=0.
- **Mobile.** Four coloured balls on a cross, hanging 0.55 m in front of its eye at 1.05 m.
- **Ribbon.** Purely visual (no force). In acquisition it goes from the right ankle to the mobile; otherwise from a stand to the
  mobile.
- **Contingent.** While tied, the mobile turns at 9 rad/s per m/s of right-foot speed, dying away in about 0.7 s.
- **Phases** (lived time; ACT_SEC 0.25 s):

  | phase | time | steps |
  |---|---|---|
  | baseline | 0–60 s | 240 |
  | acquisition | 60–240 s | 720 |
  | extinction | 240–300 s | 240 |

- **Yoked arm.** The mobile replays, frame by frame, the turning recorded in the contingent life of the same seed. Same sights and the
  same amount of motion, with no link to its own acts.

## Being

The carried being `practice_state_g1d_life.pt` (171/171 acts, 281/281 senses joined), with its usual drive: learning progress +
own-effect + eye-head pull + noise. No value organ, and nothing added for this test. Its own leg acts (each leg joint ±) are counted
per leg; the left leg is the untied control.

## Measures (per seed; rates are acts per minute)

- **R_ratio** = right-leg act rate in the last 60 s of acquisition ÷ right-leg act rate in baseline. **L_ratio** is the same for the
  left leg.
- **Secondary:** the same ratios with foot travel (m/min) in place of acts. Foot travel includes reflexes and general movements.
- **Extinction (secondary):** right-leg rate in extinction ÷ late acquisition.
- **Range:** chance = 1.0. An agent that only kicks the right leg in acquisition would score about 14, so the bar is reachable.

## Bars (seeds 41, 42, 43; contingent and yoked; each seed read once)

1. **Learning (Rovee-Collier's criterion):** contingent R_ratio ≥ 1.5 on at least 2 of 3 seeds, and the mean over seeds ≥ 1.5.
2. **Its own act, not the sight:** the contingent R_ratio exceeds the yoked R_ratio of the same seed on at least 2 of 3 seeds, and the
   mean difference is ≥ 0.5.
3. **The tied leg:** contingent R_ratio − L_ratio ≥ 0.3 on average.

**MET** = 1, 2 and 3. **NOT MET** otherwise, reported with numbers.

**Expected mechanism, stated before the read:** its own-effect drive should come to favour acts whose expected picture change is
large. If it learns "right leg → the mobile turns", right-leg acts gain. In the yoked arm right-leg acts predict nothing extra.

**Runs:** SIDE=1 (the founder's viewers are untouched), 3 at a time, 3 threads each. Contingent first, then yoked with each seed's
trace. Traces are kept in the scratchpad.

## Verdict (12-14, seeds 41-43): NOT MET

Rates are right- or left-leg acts per minute; ratio = last 60 s of acquisition ÷ baseline.

| seed | contingent right, base → late | R_ratio | L_ratio | yoked R_ratio | mobile turn (both arms) |
|---|---|---|---|---|---|
| 41 | 16.3 → 16.3 | 1.00 | 2.29 | 0.61 | 24 rad |
| 42 | 20.2 → 16.3 | 0.81 | 1.27 | 0.93 | 21 rad |
| 43 | 15.4 → 16.3 | 1.06 | 1.29 | 1.78 | 28 rad |

| bar | needed | result |
|---|---|---|
| 1. learning | mean R_ratio ≥ 1.5 | 0.96 — not met |
| 2. contingent vs yoked | mean difference ≥ 0.5 | −0.15 — not met |
| 3. the tied leg | mean R_ratio − L_ratio ≥ 0.3 | −0.66 — not met |

Foot-travel ratios show the same: no rise of the tied leg.

**Reading.** It did not find, within 3 minutes, that its right foot turns the mobile. Its right-leg acts stayed at chance.

**Not tested, only candidates for why (for a later, separately registered try; nothing here was changed after the read):**
1. Too little to learn from. About 12 of its 171 acts move the right leg, so it made about 50 right-leg acts while tied. Seated, a leg
   act moves the foot little, so the mobile turned only 21–28 rad over 3 minutes. Infants get 9–15-minute sessions over two days.
2. Its eye may not have been on the mobile when it moved. Its own-effect drive weighs the predicted change where the fovea is and in
   the whole frame. Where its gaze was during acquisition was not logged.
3. Its drive takes an act's expected change, but it has no reason to repeat an act because of a change. Infants are thought to kick
   more because the moving mobile is rewarding, which is a value. That points back to V1: value does not yet move its choice.
