# Quadruped probe: the arm being in a four-legged body (registered 2026-12-14, before running)

**Amended before any run (founder 12-14: "로봇개는 이왕이면 기존에 존재하는 unitree나 이런 애들로"):** the body is the OFFICIAL
Unitree Go2 (scene_go2.py; MuJoCo Menagerie unitree_go2, BSD-3, fetched with fetch_go2.py): 12 leg joints as position targets within
the Go2's own torque limits, standing in its own 'home' pose at the start, plus the being's pan/tilt head with the canon eye on the
front of the trunk. Other dog = a second Go2 tinted blue, stepping around its home pose. Fallen = trunk below 0.15 m (standing 0.26 m).
The hand-built scene_quad.py stays only as a fallback. SCENE=go2 below wherever the text says the quadruped.

Founder 12-14: "그래 간단히 넣어 보기도 하자". This is a short diagnostic of what breaks in a body of a completely different kind.
It is not a gate.

## Setup
- **Body (scene_quad.py, hand-built, no download):**
  - torso;
  - four legs, each with a hip and a knee (8 joints);
  - a head with pan and tilt carrying the canon eye. The eye now rides on a body that can walk and fall.
- **World:** a floor, a big mirror ahead, a cube, and a second quadruped (blue) moving on its own.
- **A (carried):** the mirror-test arm being (practice_state_eye_simple.pt).
  - Its first-layer channels are remapped as unnamed channels: the k-th old joint feeds the k-th new joint, head stays head, stay stays stay.
  - The two joints the arm did not have start at zero.
  - The foretellers are otherwise unchanged.
- **B (fresh):** a new being in the same body.
- 4,000 steps each, one after the other, CPU, SEED 0.

## Read (observer)
1. Early own-act miss: the magno foreteller's error on the act taken, first 500 steps. A vs B.
2. Separation, as in the transfer test: self/other and mirror/other on the parvo own-effect, with the fovea counts.
3. Body: share of logged moments the torso is fallen (height < 0.10 m), and how far the torso travels from its start.

## Expectations written now, to compare against
- A's early miss may be lower than B's, as on SO-101, or higher: an arm's "my act moves this part of the picture" is wrong for legs that move the whole view.
- The eye sits on the moving body and sees little of its own body except in the mirror, so self_direct samples may be few.
