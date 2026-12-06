# Choosing what to watch (registered 2026-12-07, before any run) - founder: "그 영상 고르기 실험 등록해서 진행해"

Question: the smallest form of "it finds knowledge by itself" - given a library of videos, does a learner that picks its
next clip by its own LEARNING PROGRESS learn the world faster than one that picks at random, and does it avoid the two
traps (noise it can never learn; stills with nothing to learn)? Background: Oudeyer & Kaplan learning progress; our dark
room toy (surprise was trapped by noise, progress escaped). Design-general, no being carried: the progress signal is the
second bedrock already decided; the choice from it here is a fixed bandit (softmax over each clip's recent drop in its own
miss), named as a scaffold, not as the being's learned choice.

Library: 60 EPIC watched videos (the eye 64 x 40 at 4/s), plus 6 NOISE clips (fresh random frames every beat - unlearnable)
and 6 STILL clips (one frame repeated - nothing to learn), 72 in all. Held out: 4 other EPIC videos (never in the library).
Learner: the size-S world model of the size scan (same code), 4,000 updates, batch 32 x 16 beats; each update draws its 32
sequences from clips chosen by the arm:
- **progress**: per clip, learning progress = (its miss 20 draws ago - its miss now), smoothed; softmax (temperature 0.02)
  over progress, 10% uniform exploration;
- **random**: uniform over clips;
- **surprise** (control): softmax over the clip's current miss (the "chase error" rule), 10% exploration.
Seeds 27701, 27702.
Reads: (1) held-out next-view ratio (miss / "nothing changes") after 4,000 updates; (2) share of draws spent on noise and
on still clips.
Bars (mean of seeds): progress held-out ratio <= random - 0.005; progress spends <= 10% of draws on noise + still; the
surprise control spends >= 25% on noise (shows the trap is real here).
MET -> the next step moves the choice into the being (its own value of the next clip, learned from progress as bedrock),
then the same on the glasses (what to look at, whom to ask). NOT MET -> progress does not pay at this size: record, no tuning.
  python glasses/choose_watch.py

## Result (2026-12-07): NOT MET - and the trap it was built around did not appear
| arm | held-out ratio (mean of 2 seeds) | draws on noise | on still |
|---|---|---|---|
| progress | 0.9814 | 7.8% | 7.4% |
| random | 0.9834 | 8.4% | 8.4% |
| surprise (control) | **0.9757** | 6.6% | 3.0% |
Bars: progress vs random -0.002 (bar -0.005) - miss; progress on noise + still 15.2% (bar <= 10%) - miss; the surprise
control on noise 6.6% (bar >= 25%) - the trap was not real here.
Reading, plainly: in this world model the miss is measured against its own slow eye (JEPA latent), and the slow eye
maps fresh random frames to nearly the same code - so noise is not surprising and not unlearnable in that space; the
noisy-TV trap of pixel-level curiosity does not arise. Choosing by prediction error then simply means choosing the
harder real videos, which helped most (0.976). Progress per clip was too small and noisy over 20 draws to steer far from
uniform. As registered: progress does not pay at this size - recorded, no tuning. First miss of this form.
What it tells the design (observation, not a claim): a JEPA-style target already shields the being from the noisy TV;
the open question moves to stills (dark room), which both curiosity forms here avoided (3-7%).
Three lines - developer gave: a bandit over clips; being got: nothing (design-general); carried: nothing.
