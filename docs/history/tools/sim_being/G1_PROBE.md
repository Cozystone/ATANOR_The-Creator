# G1 seated upper body: first life in a humanoid body (registered 2026-12-14, before running)

Founder 12-14: "G1 상체로", then "좀 거울 가까이 앉히는 건 어때" (applied before any run: the mirror is just beyond the table, 0.95 m).
This is a short diagnostic of the next main body, not a gate.

## Setup
- **Body (scene_g1.py):** the OFFICIAL Unitree G1 with hands (MuJoCo Menagerie g1_with_hands.xml, BSD-3; fetched with fetch_g1.py).
  - It sits on a stool with the pelvis fixed; the legs are held bent and are not the being's.
  - The being's joints: waist 3, two arms 7 each, two three-finger hands 7 each, = 31. They run on the G1's own position actuators within its own force limits.
  - Its head sits on a pan/tilt neck carrying the G1 head shell and the canon eye.
  - 2 × 33 + 1 = 67 acts and 33 joint senses.
- **World:** a table with a cube in front, the mirror just beyond it, and a second seated G1 (blue) at the side, moving on its own around its resting pose.
- **A (carried):** the mirror-test arm being. Unnamed channels: its 6 old joints feed the first 6 new ones (waist 3 + left shoulder 3), head stays head, stay stays stay. The other joints start at zero.
- **B (fresh):** a new being in the same body.
- 4,000 steps each, one after the other, CPU, SEED 0. These run before the Go2 probe (founder chose G1 as the upper-body line).

## Read (observer, as in the transfer test)
1. Early own-act miss: magno foreteller error on the act taken, first 500 steps. A vs B.
2. Separation on the parvo own-effect at the fovea: self/other and mirror/other, with fovea counts.
3. Body space: how often its own hand (left wrist) is in the eye's view, and the share of the eye's time on its own body directly vs in the mirror.

## Expectations written now
- The hands rest at the sides and start out of view; whether it brings them into view (hand regard) is part of what we see.
- 67 acts make babbling slower to cover: a 4,000-step life tries each act about 60 times.

## Amendment 1 (12-14 13:20, body change; founder chose option 2: "2번으로 일단 해 보자")
The first A run (~725 steps) turned its waist far round (yaw +19 net steps of 14 deg) and leaned, looking at the floor. The G1 waist
turns +-150 deg; a seated person's trunk about +-40. The waist is now HUMAN-ranged: yaw +-40 deg, side-bend +-20, lean back 10 /
forward 30 (HUMAN_WAIST in scene_g1.py; the actuators inherit the ranges). That stopped run and a B run cut at start are void.
Restarted from step 0, A then B, same reads.

## Result (12-14 14:07; A sim_g1_A_carried_1797221684.jsonl, B sim_g1_B_fresh_1797223255.jsonl; human-ranged waist)
| | A carried arm being | B fresh |
|---|---|---|
| early own-act miss (first 500 steps) | **0.0177** | 0.0397 |
| self/other own-effect at the fovea | 0.25 | **1.12** |
| mirror-self/other | 0.25 | 0.96 |
| eye time: own body / mirror self / other G1 / background | 13% / 10% / 11% / 66% | 22% / 9% / 19% / 51% |
| moments its hand was in view and moved | 38 | 42 |

**What carried, and what got in the way:**
- **Carried:** foresight of the whole picture. A's early miss is 55% lower, as on SO-101.
- **Got in the way:** telling its own body from the other. A rates its own body's own-effect FAR below the other G1's (0.25). B, fresh, is near the old bar (1.12). The arm's six joints were mapped onto the waist and the left shoulder by number. That likely gave it wrong beliefs about what each act moves, which it had to unlearn. This is not tested yet.
- **Not happening yet:** in neither life do the hands come into view much, about once every 100 steps. There's no hand regard yet: the hands rest at the sides and the eye looks ahead.

One seed each; a probe, not a verdict.
