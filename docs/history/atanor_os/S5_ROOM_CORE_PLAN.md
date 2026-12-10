# S5 plan: the core's way of living, grown in the room, no layer (2026-12-09)

Design by an independent planning agent (read-only), kept here as the working plan. Compute figures are guesses.
Decision on `--fardet` / chrono birth waits for the C15 verdict (default: detached, default birth).

## What differs today
The room Being (`tools/og3_room.py`) is an actor-critic: its state is shaped by reward gradient, it has a learnt policy and
sampling, a 32-beat gradient span, and hand parts the core lacks (fixed centre-column read, rate/motor column machinery,
assoc write gate, PROTO/rho schedule). Nothing in it foretells the next picture. The core (`tools/core_c0.py`) shapes its
state only by foretelling its next input and takes `argmax_a pre(h,a)[felt] + far(h,a)`.

## Smallest room core
- **Foretold:** a fixed sensor reduction - the real picture average-pooled 4x4 to 3x10x16 = 480 numbers, plus felt, store,
  last act (5) = 487. Not the full 7,680 pixels (decoder larger than the core), not a learnt code (can collapse).
- **Net:** the bench `Core` with sizes changed only: `GRUCell(487, hid)`, `pre: (hid+5) -> 487`, `far: (hid+5) -> 1`;
  hid 128 first (~240k weights), then 64. BPTT over the whole 192-beat life.
- **Felt vs picture:** each channel's squared miss divided by its own running variance (a sensor property), no hand weight.
- **Far head and argmax:** unchanged, five one-hots. **Adapting eye:** not built first; the one registered retry if sameness fails.
- **Interface:** `forward(img, felt, store, last, h) -> (h, lg, v, q)` with `lg = pre_felt + far`, so `j3_dev3.live`,
  `og_turns.read`, `k2_j3_own.read` work unchanged.

## Growth: one mixed world from birth, two phases of acting
Phase A: foretell only, acts sampled by foretold felt / its own rms miss. Phase B: add far, argmax.
Mix per update: 3/10 told Carry/Turns (banner 16 beats, then gone 176); 3/10 DemoLife shown (20% with the job flipped after
the demo); 1/10 DemoLife hidden; 3/10 TurnsAsk untold (half deaf, 30% answered 1-10 beats late, 30% answer shown 4 beats).
Reuse as-is: `O.Room`, `og_carry.Carry`, `og_turns.Turns`, `j3_dev3.TurnsAsk`, `j3_dev3.demonstrate`, `k2_j3_own.DemoLife`.

## Before any bar (no training) - `tools/s5_ceilings.py`
Oracle (scripted with world state: turn to the due kind, walk, do) for Carry and Turns; floors (uniform random acts;
nearest-thing presser) - if random acts yield almost no touches, Phase A has nothing to learn from; foretelling baselines
(copy-last-frame, mean-frame, predict-zero felt on `do` beats); pooling check (thing colour and bearing recoverable from the
pooled picture at 1-7 cells); old-being reference (told due .80, alive .53, shown first_due .55).

## Gates (register before reading; >= 3 lineages from scratch)
G1 end of Phase A: felt miss on `do` beats below predict-zero; picture miss on turn beats below copy-last.
G2: told Carry and Turns due share and alive >= the old Being, as a fraction of the oracle.
G3: the K2 reads (shown first_due >= told - .05 with asked <= .20; hidden asked >= .80; shuffled below shown), then
`tools/j3_exam.py` on spare sealed seeds.

## Traps
Copying the centre-column read or rate/motor machinery; choosing the pool size to fit the banner/tile layout; a hand weight
on felt; `--src` from a reward-trained being; quietly adding epsilon exploration; sequential stages; PROTO/rho; expecting
short gaps to teach long holding (C14). The demonstrator is a reward-trained being: allowed as world, but recorded.

## Ceilings measured (2026-12-09, `tools/s5_ceilings.py`, seeds 27907 / 27908, 2,048 lives per cell, no learning)
| world | policy | alive | store | due/life | wrong/life | zero-touch lives |
|---|---|---|---|---|---|---|
| carry | oracle | .883 | .834 | 10.12 | 0 | .117 |
| carry | random | .004 | .001 | 0.14 | 0.26 | .688 |
| carry | nearest presser | .088 | .052 | 1.91 | 3.52 | .117 |
| turns | oracle | .883 | .835 | 9.91 | 0 | .117 |
| turns | random | .001 | .000 | 0.12 | 0.24 | .688 |
| turns | nearest presser | .001 | .001 | 0.71 | 1.71 | .117 |
- **Random acts give Phase A almost nothing** (0.4 touches a life, 69% of lives none, dead by ~beat 84): the bench's
  "act anyhow and foretell" start does not carry to the room as it is.
- **Alive is capped at ~.88**: 13.8% of lives start inside the wall ring and 85% of those can never move. The old being's
  told alive .53 is to be read against .88.
- Pooled 4x4 picture: kind colour recoverable .99-1.0 at 1-7 cells; banner top row exact. Copy-last beats mean-frame for
  random acts, not for purposeful turns / do. Felt predict-zero miss on `do` beats: .28-.43 (random), 1.33 (oracle).
- Cost: 13.9 ms a beat at n=256 -> ~1,350 updates an hour for the world alone.
**Design consequence (to register with the room core):** a nurture phase of CARRIED lives - another's acts move its body
while it only foretells (as young animals are carried before they act) - mixed in at birth and removed later, like C8's
surprise. Experience given, no behaviour rule. The carrier (oracle script or an old being) is world, and is recorded as such.
