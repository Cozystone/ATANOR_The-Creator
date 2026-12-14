# Anticipatory gaze: does the eye go where its own hand is about to be? (registered 2026-12-14, before running)

Founder 12-14 picked option (a): "예언이 눈을 끌게".

## What changed in the being (EXPECT=1)
- The being now chooses its next act at the end of the moment, using the same weighing it already uses. That chosen act is its intention.
- Its own magno foreteller predicts where that act will change the picture. If the predicted change at a landing place is larger than the newborn reflex threshold (3 × noise), and larger than the real motion the reflex would chase, the eye jumps there first. The jump follows the same newborn rules as any other: 0.6 s latency, 80% landing.
- Nothing tells it where its hand is. Whether this lands on the hand depends on what its foreteller has learned.
- Head acts are left out, because a head turn changes the whole picture.

## Arms
Each arm runs one after the other on the CPU. Both start from the mirror-test being (`LOAD=practice_state_eye_simple.pt`) in the simple scene, with SEED 0 and 6,000 steps:
- X (expectation): EXPECT=1
- C (control, reflex and newness only): EXPECT=0

## Measure (observer only)
The observer projects the hand (jaw body) into the eye's picture.
- **Which steps count:** an arm act, with the hand in view before and after, that moves the hand more than 3 px.
- **Lead:** distance from the fixation to the hand before the act, minus the distance from the fixation to the hand after the act, in px. Lead > 0 means the eye was already nearer where the hand went.
- **Oracle ceiling:** the mean hand movement. This is the lead an eye that sat exactly on the next hand position would score.
- **At-next:** the share of counted steps where the fixation was within 16 px of the next hand position.

## Bars (set now)
The bars are read over the last 3,000 steps of each arm.
- **MET:** all three hold.
  - X's mean lead is above 0.
  - X − C is more than 2 standard errors. The standard errors come from the counted steps' 25-step window means.
  - X's lead is at least 10% of the oracle ceiling.
- **PARTIAL:** X − C is above 2 standard errors, but the lead is under 10% of the ceiling.
- **NOT MET:** otherwise.
- **Too thin to judge:** X has fewer than 100 counted steps.

## Caveats written now
- One seed per arm.
- In a 150-step smoke test the hand was countable only about once every 25 steps, so the samples are thin.
- C can show a negative lead: a reflex eye chases motion and lags behind it.

## Result (12-14 07:20; X sim_antic_X_1797198253.jsonl, C sim_antic_C_1797199345.jsonl)
Last 3,000 steps:
| arm | counted steps | lead (px) | SE | oracle ceiling | eye at the next hand position |
|---|---|---|---|---|---|
| X (expectation) | 460 | -1.50 | 0.45 | 12.47 | 11.7% |
| C (reflex only) | 207 | -1.34 | 0.63 | 10.08 | 15.5% |

X made 229 expectation jumps. VERDICT: NOT MET. X's lead is below 0 and no better than C. Both eyes lag the hand slightly.

Diagnostic, done after the verdict to explain it and not a bar: a 1,500-step run of X with SEED 1.
- Expectation jumps that had the hand in view (73) landed on average 42.6 px from where the hand was and 42.2 px from where it went.
- The fovea is 16 px wide, so the jumps were going to neither place. The expectation does not point at the hand.
- Likely causes, not yet tested:
  1. The magno foreteller's predicted change for one act is smeared across the frame. The camera being showed the same blur.
  2. The 24 landing places are about 28-36 px apart and lie only within ±30 deg, so the hand is often off the grid.

## Blur check (12-14, founder "블러 먼저 확인"; tools/sim_being/blur_diag.py; X being, 400 random arm acts, fixation at centre)
| map | correlation with the real change | mass in the top-5% real-change cells | peak distance to the next hand |
|---|---|---|---|
| A: predicted minus now (the map the eye used) | 0.30 | 24% | 41 px |
| B: predicted minus the predicted stay | 0.28 | 24% | 41 px |
| real change itself | 1 | - | 21.5 px |
| uniform / a random point | 0 | 16% | 111 px |

- **The predicted change is smeared.** It puts only 1.5× the uniform share where things really change, and its peak lands about twice as far from the hand as the real change's peak. The eye's jumps landed at 42 px, which matches this peak, so the prediction is where the loss happens. The landing grid is a smaller part of it.
- **The smear is not a shared blur.** Subtracting the predicted stay (B) does not help, unlike the camera being's fix. The foreteller does not know well WHERE one act changes the picture.
- **Even the real change's peak sits 21.5 px from the jaw point**, because change appears both where the arm leaves and where it arrives, along the whole arm. So a ceiling below perfect exists for any change-led eye at this grid.
- **Likely reason, not tested:** the magno foreteller is 3 conv layers of 3×3 on 40×64 (receptive field about 7 cells), with the act broadcast to every cell. Each cell must guess from a small patch whether the moving arm will pass through it.

## Wide foreteller, offline check (registered 12-14, before running; founder "예언기 시야 넓히기"; tools/sim_being/fore_wide_check.py)
Three magno foretellers are trained on the SAME recorded transitions: the simple scene, random arm acts and stay, and the other
arm on its own schedule. Each gets 4,000 training transitions and 4,000 updates of batch 32 on the same batches, and all are
read on 600 held-out transitions.
- **old:** the current MagnoFore, 11k weights, receptive field about 7 cells.
- **bignarrow (control):** 253k weights with the same narrow view (4 layers of 3x3). It separates "more weights" from "sees farther".
- **wide:** an encoder down to 5x8 and back with skips, 269k weights. Each bottom cell covers the frame.

The measures are the blur check's three: corr, mass in the top-5% real-change cells, and peak-to-next-hand distance.
The ceiling is the real change's own peak.

**Bars:**
- **WIDE MET:** all three hold.
  - wide's peak is at or under 30 px.
  - wide's corr is at least 0.45.
  - wide beats BOTH old and bignarrow on peak and on corr.
- **PARTIAL:** wide beats both on both measures but misses an absolute bar.
- **NOT MET:** otherwise.

If MET, the anticipatory-gaze test is re-run with the wide foreteller inside the being. The weights can't be carried over, so it
needs a new 12,000-step practice, then X and C at 6,000 steps each, with the same bars as above.

## Wide foreteller, offline check RESULT (12-14; same 4,000 training and 600 held-out transitions; 4,000 updates each)
| foreteller | weights | corr | mass in the top-5% real cells | peak to the next hand |
|---|---|---|---|---|
| old (narrow, small) | 11k | **0.300** | **0.375** | **41.7 px** |
| bignarrow (control) | 253k | 0.013 | 0.306 | 128.7 px |
| wide | 269k | 0.080 | 0.316 | 100.8 px |
| ceiling / uniform | - | 1 | 0.306 (uniform) | 26.1 px (real change's own peak) |

**VERDICT: NOT MET.** Wide is far worse than old.

**Reading (not a bar):** both large foretellers sit at chance on mass and far off on peak, whether they see wide or narrow. So their size, not their view, is what failed. The likely cause is that they settled on "nothing changes": with a residual output, the near-zero change explains most of the picture. That would leave |pred − now| a flat, tiny noise. Their predicted-change size was not logged, so this is not yet checked.

What this shows: under this training (4,000 updates, lr 2e-3, the being's own setting), a bigger foreteller does not even learn what the small one learns. A wider view can't be judged until a large foreteller learns at all. The next check is to log each foreteller's predicted-change size and loss.
