# Hand-written parts ledger (2026-12-07; founder: «다 덜어낼건데»)

Every part the developer wrote that shapes what the being does or what it is trained toward. Progress = a line moved to "removed",
with the read that showed the being does as well or better without it. The fixed bedrock the founder approved is listed apart: it is
meant to stay. Locations are file:line as of commit 6a65b1a2.

## Removal order (founder 2026-12-07, after the J3 official read)
1. C1 + C2 together: the doubt switch and the fixed information weight go into G2's main run - precision learnt from its own history.
2. C7: no more argmax-only reads; the being's own sampling, so G0's machine-like stiffness can loosen.
3. D6 first of group D: the belief moves from a painted 'inner banner' into the being's own state. D4 / D5 (the job's rule, fixed
   pixel places) wait until sight and sequence learning are stronger.

## A. Bedrock (founder-approved, kept on purpose)
| part | where | note |
|---|---|---|
| wholeness `whole() = 1 - mean squared deficit` (room: `1-(1-s)^2`) | tools/og3_room.py:31 | the only reward; founder 2026-11-20 |
| own effect (information gain of an act) in value | tools/device_pair.py OwnEffect; glasses sims | founder 2026-12-07 "Yes, add it" |
| learning progress as the second bedrock | emerge / glasses value | founder 2026-11-29 |

## B. Learning machinery (how weights change - a brain's learning rule, cannot be zero, can be made smaller and general)
| part | where | hand-set number |
|---|---|---|
| actor-critic loss: policy gradient + 0.5 value + q-loss | tools/og3_room.py:218 | weights 1 / .5 / 1 |
| entropy bonus | tools/og3_room.py:218 | .01 |
| discount | tools/og3_room.py:216 (.97); reads use .99 | .97 |
| prophet loss (predicted change of a touched thing) | tools/og3_room.py:218 | `prophet` weight |
| growth schedules: interleaved lives, free stages, stop rules | tools/og_*.py | per experiment (nurture) |

## C. Behaviour rules and switches (to remove)
| # | part | where | status / removal path |
|---|---|---|---|
| C1 | J2 doubt switch: test once evidence < e^-3 | tools/og_j2_explore.py live_chooser `doubt_at` | G2-dev 12-07 NOT MET: removed, changed bodies +.03-.08, but own-body cost .065-.068 (bar .05) - its self-reading false-alarms; one second try left |
| C2 | J2 info weight beta = 1 | same | replaced by the share of life ahead in G2-dev (best in price); tied to C1's verdict |
| C3 | J2 'a branch that fed is the hand' (+5 / -5) and 'no food after do' (-.5) | same, L updates | learn from felt outcome like any other evidence |
| C4 | J2 'stay and do look alike unless it wants to do' merge | same | should come from its own motion statistics |
| C5 | J3 show-itself-or-ask rule (expected worth with 3 practiced worths) | tools/j3_price.py, j3_dev*.py `layer` | derived from its own worths, but the rule's form is mine; G2: ask/test as acts in one score |
| C6 | associative memory writes only after a hand use | tools/og3_room.py:165 | let the write gate be learnt (or write always, decay learnt) |
| C7 | greedy argmax in every read; glasses gaze argmax | reads in tools/*; glasses/glass_day.py:140 | **PC reads: removed 12-07 (C7-dev MET)**; glasses gaze: pending, change when not worn |
| C8 | glasses: night only after 2 min off the face while charging, >= 4 kept, >= 8 new | glasses/glass_day.py:91 | sleep pressure as a bedrock deficit (fatigue = opportunity cost, report G4) |
| C9 | glasses: glance (sharp look) every fovea_s seconds; eye 0.55 'sharp look only on surprise' (built, not installed) | glass_day.py:165; MainActivity.kt | the being chooses when to look (an act with a cost) |
| C11 | glasses gaze: fovea moves to the worst-foretold column only if it misses 1.25x more (hysteresis) | glasses/glass_day.py:137-139 | **deployed 12-07 (E-magno)**: gaze drawn in proportion to the magno miss (no threshold, no argmax); verdict after a day of wear |
| C12 | glasses 'surprised' = surprise above mean + 2 sd of the last 40 beats (lights the display, eye 0.55 sharp look) | glasses/glass_day.py:143 | from its own precision (G2), not a fixed 2 sd |
| C13 | M2 babble schedule: one babble every 2 s (founder, was 15 s), 8 random goals, 1 in 5 repeats | glasses/glass_day.py (patch_babble.py) | as M1's; later the being chooses when and what (learning progress) |
| C14 | no night while babbling is on (founder 12-07) | glasses/glass_day.py (patch_babble_awake.py) | founder's rule for M2; sleep pressure as a felt deficit later (C8) |
| C10 | glasses fuses: save at low battery / low memory | glass_day.py:152-154 | body guards (OS level) - keep as reflex or make the deficit felt |

## D. Task knowledge written into layers (the largest debt)
| # | part | where | removal path |
|---|---|---|---|
| D1 | J2 hypothesis space: branches are a one-to-one wiring of five acts (Sinkhorn) | og_j2_explore.py | learn which branch-act relations exist from its own experience |
| D2 | J2 motion reading (slide / residual / total change from pixels) | og_j2_explore.py motion | read from its own eye's features (magno) |
| D3 | J3 hypothesis space: 'one wanted kind among those shown' / 'ordered pair of two kinds' + 'not shown' | j3_dev2.py, j3_dev3.py layer | the being forms its own hypotheses about what another wants |
| D4 | J3 ordered-job likelihood follows the turn rule (due passes on each press of the due kind) | j3_dev3.py layer | the biggest single piece: the rule of the job is in my code, not learnt; must come from its own turns lives |
| D5 | J3 pixel reading at fixed places (tile 14:30,20:44; bar top 6 rows) | j3_price.py read_demo, j3_dev*.py frames | read through its own eye, anywhere |
| D6 | the 'inner banner': the layer paints its belief into the being's input picture | j3_dev*.py picture | the belief should live in the being's own state (slots / imagination), not in its eyes |
| D7 | the number of kinds K = 3 known to the layer | j3_dev3.py `n_kinds` | count kinds from experience |

## Removed so far
| part | removed by | read |
|---|---|---|
| (room) all hand behaviour rules of the room3d being | 2026-11-21 | room graduation |
| C1 doubt switch - priced only, not yet removed in the main line | G2 price 12-07 | .697/.753 vs .635/.679 without it |
| C7 argmax in PC reads -> the being's own sampled policy | C7-dev 12-07 | every read within .03 (most equal or better); G0 alpha .24 -> .37, CV .35 -> .46 |

| B-shift | wall-1 f4 (2026-12-08): the foreteller's shift path - 17 horizontal column shifts of the current view, mixed by weights a small net learns from the turn (x20 scale), starting as 'nothing changes' | designed structure (developer); the mapping is learnt | independent re-read 12-08: all of the turn's measured help (~1.10x vs zero turn) lives here |
