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
