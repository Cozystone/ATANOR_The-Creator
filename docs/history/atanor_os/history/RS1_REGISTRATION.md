# RS1 — 100,000-problem reference test (registered 2026-11-30, before any training run)

Question (Astra's wording, relayed by the founder): does a small recurrent learner that receives the real body's senses and the results of
its acts, after much experience, use one first result to improve the second choice on never-heard sound pairs?

## Setup (fixed)
- Learner and body: Astra's BP3 (tools/bp3_reference.py) unchanged - GRU(48) actor-critic over the whole sense vector the body's organs give
  (x), the previous gesture's code and the previous whole() change; chooses among all 90 gestures; reward = whole() change only; 32-tick
  blocks, gamma .97, Adam lr .001, entropy .01. The actual MoveBody device (hand levers, outcome +.30 at 8 beats / -.10 at 14, busy 16)
  with BP3's training schedule (a problem = 12 accepted presses; a fresh pair from the 48-sound training bank 21821, random gap and wiring;
  a new sound every 17 beats; deaths reborn). No correct hand, no problem boundary, no reversal time is given to the learner.
- New in tools/rs1_scale.py only: 512 bodies on the GPU (BP3 used 16 on CPU), the count of completed problems, the exams below; the
  initial "previous gesture" zeros are built without indexing the 90 codes by body number (same zeros; BP3's indexing breaks above 90).
- Not a replay: every body lives the real device; its acts change its later senses and outcomes fully.
- Parity (tools/results/rs1/parity.json): the same scripted 64-tick action log on CPU and GPU gave identical heard sounds, accepted
  presses, rises, deaths, and identical whole() changes (max difference 0.0).
- Speed (tools/results/rs1/speed_*.json): 64 bodies 1,219 body-ticks/s, 128 2,373, 256 4,083, 512 5,808 (2.4 GB GPU). About 213 ticks per
  completed problem: 100,000 problems is about 1 to 1.5 hours per learner seed.
- Budget: 100,000 completed problems pooled over 512 bodies per learner seed (about 195 per body - close to one native life of ~150).
  Three independent learner seeds: 22101, 22102, 22103. GPU: at most 3 jobs counting the 8769 viewer (two seeds at once, then the third).
  Recipe flags: none set (as BP3 ran).

## Exams (fixed)
- A twin = two lanes from the same start state with the same sound pair and first sound; they differ only in the wiring. Greedy acts, so
  twins make the same first press until their first outcomes differ. Scored: the second accepted press right or not, only on twin pairs
  whose first accepted presses match (same gesture, same beat) and who both reach a second press. Half the twins hear the first sound
  again, half the other sound.
- Development exam (curve, never decides): bank 22051, 48 lanes (12 pairs), at 1k, 3k, 10k, 30k and 100k completed problems and on the
  young (untrained) learner of the same seed.
- Final exam (read once, after training ends): bank 22061, 96 lanes (24 pairs x 2 wirings x repeat/switch), never heard in training or
  development: young (same seed, untrained) vs adult; and the adult with the twins' fast state h exchanged 15 beats after the first
  accepted press (both outcomes felt, device still busy) - slow weights fixed, only h moved.
## Decision (fixed)
- Gain = adult right - young right on the final exam (of the scored lanes). PASS when gain >= +10 lanes in at least 2 of the 3 seeds and
  pooled over the three seeds is positive, AND in those passing seeds exchanging h removes at least half of the gain.
  Then: a fast state grown on the real body's senses is used for a new problem's choice -> invest in moving it into the main being.
- Otherwise flat: no gain shown for this configuration and budget -> close it; do NOT go straight to 1,000,000 problems.
- Report per seed: completed problems pooled and per body, deaths, seconds, the development curve, the three final counts.
## Result (2026-12-01; seeds 22101 and 22102 complete, 22103 running)
| seed | completed problems (pooled / per body) | deaths | final exam right / scored: young | adult | adult, h exchanged |
|---|---|---|---|---|---|
| 22101 | 100,037 / 195.4 | 84,943 | 16 / 32 | 48 / 96 | 48 / 96 |
| 22102 | 100,004 / 195.3 | 84,896 | 48 / 96 | 54 / 96 | 49 / 96 |
Development exam (right/scored of 48) by 1k, 3k, 10k, 30k, 100k: 22101 2/4, 0/0, 26/48, 24/48, 24/48; 22102 24, 24, 24, 24, 25 of 48.
Gain: 22101 none (adult 50% = young 50% of what each scored; the young scored only 32 lanes); 22102 +6 lanes (below +10), of which
exchanging h removes 5. With two of three seeds below the bar, the registered PASS can no longer be reached whatever 22103 shows:
NOT PASSED - this configuration and budget (BP3 learner and world, 100,000 problems, ~195 per body) shows no gain; closed, and not to be
scaled to 1,000,000 as registered. Seed 22103 is let finish for the complete record.
Reading: a small h-carried gain may exist in 22102 (54 -> 49 when h is exchanged), too small to count. Two causes stay apart and are not
settled here: the experience budget (the synthetic MR1 needed ~770,000 problems; MR0 failed at ~77,000) and the narrowness of BP3's world
(one rhythm, one relation family). Next tests of this question belong in lawful, varied worlds (ND-style), not more of the same.

Seed 22103 (finished 2026-12-01): 100,050 problems, 5,193 s; final young 0/0 scored (it never reached a second press), adult 49/96, adult
with h exchanged 48/96; development 0/0, 9/16, 24/48, 21/48, 25/48. Adult at chance; no gain. Pooled verdict unchanged: NOT PASSED.
