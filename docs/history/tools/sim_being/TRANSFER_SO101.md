# Transfer test: does a body learned on a simple arm carry to the real SO-101? (registered 2026-12-14, before running)

Founder 12-14: "일단 지금 동향부터 보고 이 단순 모델게 SO-101로 전이되나 보자. 그럼 진짜 레전드니까."

## Setup
- Practice body: the simple SO-101-like arm (scene.py), 12,000 steps (sim_being.py, SCENE=simple), saved foretellers.
- Test body: the official SO-101 (scene_so101.py; TheRobotStudio/SO-ARM100, Apache-2.0) - other look, lengths, masses, motor model.
  Same world otherwise: table, cube, mirror, eye camera, a second SO-101 (tinted blue) moving on its own schedule.
- Same 13 unnamed acts (6 joints + / -, stay) and 6 joint-angle senses, normalised by each body's own joint ranges.
- A (transfer): the practised being, LOAD=practice_state.pt (the practice run saves there), SCENE=so101, N steps.
- B (fresh): a new being, SCENE=so101, the same N steps.
- N = 4,000 steps each, run one after the other (CPU; GPU rule).

## Measures (observer only; the being is never told which pixels are 'self')
1. Separation: its learned own-effect map, relative to background, on self (direct), self in the mirror, and the other arm.
   Steps until self/other >= 1.25 AND mirror-self/other >= 1.15, holding over 500 steps.
2. Early own-act miss: mean foreteller error on its own acts in the first 500 steps.

## Bars (set before running)
- Transfer MET: A reaches the separation at most half of B's steps (or B never reaches it in 4,000 and A does), AND A's early
  own-act miss is lower than B's.
- Transfer PARTIAL: one of the two.
- Transfer NOT MET: neither - the practice did not carry to a new body (then the body must be learned again; still a finding).

## Caveats written now
- One seed per condition; the other arm's schedule and the being's choices are random, so differences under ~20% are noise.
- The simple arm's practice reached self/other ~1.35 and mirror/other ~1.28 at 2,000 steps (not yet finished at registration).

## Amendment 2026-12-14, before ANY transfer run (no A/B result existed)
Founder: "이제 좀 무르익었으면 정석판으로 다시 거울 시험 한 다음에 전이해 보는 게 어때". The magno-only practice (sim_being.py) was
stopped at ~6,700 of 12,000 steps; the transfer is now done with the canon-eye being (sim_being_eye.py), which feeds the fovea to
learning (founder had found that the earlier being ran the canon retina without using it).
- Practice: SCENE=simple, 12,000 steps, sim_being_eye.py (mirror test on the simple arm first).
- A (transfer): LOAD=practice_state_eye_simple.pt, SCENE=so101, 4,000 steps. B (fresh): SCENE=so101, 4,000 steps.
- Measures and bars as above, computed on the PARVO own-effect at the fovea (self-direct / self-in-mirror / other / background,
  each relative to background, aggregated over 500-step windows from the logged sums), plus the magno map as a second reading;
  early own-act miss = magno foreteller error on its own acts, first 500 steps.
- Mirror test (practice run), read before transfer: parvo own-effect with the fovea on self-in-mirror vs on the other arm, last 4,000
  steps; MET if mirror-self/other >= 1.15 and self-direct/other >= 1.25 (same bars), with at least 100 fovea samples on the mirror arm.
- Amendment 2 (12-14, observer rule only, before any mirror sample existed): in 775 steps the fovea was never counted on the mirror arm
  (it rarely fills a quarter of the fovea). The mirror arm now counts at a tenth of the fovea; arms seen directly still need a quarter.
  The run was restarted from step 0.
- Amendment 3 (12-14, body change before any mirror result; founder: "존재가 시점을 스스로 돌릴 수 있게 할까?"):
  the eye now sits on a HEAD with a pan (+-45 deg) and tilt (+-30 deg) neck, in both scenes; the head is part of its body (seen in
  the mirror, counted as self). 17 acts (6 arm joints, 2 neck joints, each + / -, stay), 8 joint senses. VOR with learned gain on
  head turns; eye-head pull for big gaze shifts. The eye's reflex to motion is no longer suppressed when its ARM moves (hand
  regard, 2-3 months) - only a head turn is discounted. 24 eye landing points within the newborn field (was 12).
  Why: with a fixed eye and 12 landing points the fovea never rested on the small mirror arm (0 samples in 575 steps); checked
  that landing points can reach it in 14 of 30 random poses. The eye is NOT steered to the mirror; whether it looks there is
  part of the result. Bars unchanged; a mirror verdict needs >= 100 fovea samples on the mirror arm, else "the being did not
  look at the mirror enough" is the finding.
- Amendment 4 (12-14, scene change before any mirror verdict; founder: "거울 조금만 크게"): the mirror is 1.5x larger (0.6 x 0.42 m),
  raised so its lower edge stays above the table, in both scenes. The run restarted from step 0.
- Amendment 5 (12-14 ~01:45; founder asleep, Claude continuing): the bigger-mirror run was stopped at ~4,000 steps and restarted to
  log a SECOND, exploratory reading. What the stopped run showed under the REGISTERED reading (kept on record, not discarded):
  fovea on the mirror arm 164 times; parvo own-effect mirror-self/other 0.87, 0.54, 0.59, 0.66 per 1,000 steps (below 1: wrong way);
  self-direct/other 1.49, 0.94, 1.14, 1.44. Suspected confound: "how much would my act change what I see" is large wherever the view is
  unpredictable (the other arm moves all the time), whatever the cause.
  Second reading, ACT-SPECIFICITY at the fovea: its foreteller's error on what the fovea actually saw next when told a WRONG act minus
  when told the TRUE act. A thing that moves with my acts gives > 0; a thing that moves anyway gives ~0. Same logic as D38c in
  DEVELOPMENTAL_MAP.md. Reported next to the registered reading; it does not replace it, and no bar is set on it after the fact.

## Result 1 - canon-eye mirror test (12-14 02:21; log sim_eye_simple_1797179386.jsonl, 12,000 steps, head + bigger mirror)
Registered reading, last 4,000 steps:
- self/other 1.51 (bar >= 1.25): MET - the being picks out its own arm when it looks at it.
- mirror-self/other 0.83 (bar >= 1.15): NOT MET.
- mirror-arm fovea samples 153 (bar >= 100): met, so the miss is a real "does not see its mirror arm as its doing", not "did not look".
Second, exploratory reading (act-specificity x1000, last 4,000): own arm +4.51, mirror arm +0.73, other arm +1.51, background +0.96.
The mirror arm sits with the background and the other arm.
VERDICT: own-body discrimination YES; mirror self-recognition NO (at 12,000 steps, this body and eye).
Likely why (to test, not assumed): the mirror image is small and far (few fovea cells), mirror-reversed, and its motion is
predicted less well than the near arm's. Infants also pass the mirror (rouge) test only at ~18-24 months, long after hand regard.
Next registered step proceeds unchanged: transfer A (this being -> SO-101) vs fresh B.

## Result 2 - transfer to the official SO-101 (12-14 02:45; A sim_eye_so101_A_transfer_1797182477.jsonl, B sim_eye_so101_B_fresh_1797183183.jsonl)
Registered measures:
1. Separation (self/other >= 1.25 AND mirror/other >= 1.15 over a 500-step window): A first at step 1,300, B at step 1,000.
   A is NOT at most half of B's steps -> this half NOT MET. (A's 1,300 window rests on only ~20 fovea samples on the other arm,
   so it is weak; B's mirror/other hovers 1.0-1.3 and does not hold: 0-4,000 average 1.09.)
2. Early own-act miss (magno foreteller error on the act taken, first 500 steps): A 0.0237 vs B 0.0372 -> A 36% lower
   (beyond the ~20% noise caveat) -> this half MET.
VERDICT: Transfer PARTIAL. What it learned of its own acts carried into the new body (it foresaw its own moves better from
the start), but picking out its own arm did not come faster, and the mirror arm was not its own in either.
Over 0-4,000: A self/other 1.53 (B 1.24) - the transferred being separates its direct arm more strongly; mirror/other A 0.57,
B 1.09. Act-specificity reading is noisy in this scene (A background -9.9, driven by the first 2,000 steps) and is not used.
One seed per arm; not a final claim.
