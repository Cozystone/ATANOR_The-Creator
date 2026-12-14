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

## Amendment (12-14, before C runs; founder: "옆 개체가 걷는 모습을 보여 주는 거 어때? npc처럼")
- **C (fresh, the other dog WALKS):** a new being, 4,000 steps, SEED 0. The other Go2 now trots (scene_go2.Walker).
  - It is an open-loop diagonal trot at 1.5 steps/s.
  - It patrols ±0.3 m along its facing line, pausing 2 s at each end.
  - Checked before running: upright 100% of 90 s, and it stays in that stretch.
- **Compare with B,** where the other only shifts its joints around its standing pose. The same reads apply, plus the eye's time on the other dog.
- **Not expected yet:** imitation. There's no link from seeing a gait to the being's own legs. This only measures what watching a walker changes.
- **Also fixed before C:** the mirror glass no longer collides. A MuJoCo plane collides as an infinite wall; the frame box stays solid.

## Run D: everything together (registered 12-14, before running; founder: "다 갖췄으니 다시 시작해 보자", then "원형으로 둘러싸인 거울 속에 넣어 주는 거 어때?")
B and C were stopped before their ends, and are void.

**Setup:** a fresh being in the Go2, 8,000 steps, SEED 0. It differs from B in four ways:
- **Born lying on its belly, legs folded** (GO2_START=prone; scene_go2.PRONE). Its joint targets start there too, so its first acts do not snap it up.
- **A ring of 12 inward mirrors**, radius 1.5 m (GO2_RING=1).
  - MuJoCo draws a reflection in one mirror plane only. Checked: with 12 reflective panels, only the first reflects.
  - So the panel nearest the centre of the eye's view is made the reflective one before each eye picture (scene_go2.aim_mirror).
  - Edge panels show plain glass.
- **The other Go2 walks** inside the ring (NPC_WALK=1, patrolling trot).
- **Pose logged:** standing / lying on its belly / on its side / on its back.

**Read:**
- Share of time in each pose, and how far it travels.
- Fovea samples on the mirror self, and mirror-self/other and self/other own-effect.
- Eye time on the walking dog.

**No bars:** this is a probe for what the being does with a body it is born into lying down.

## Run D2: a livelier companion dog (12-14; founder: "npc가 좀 유연하게 본 실험체 피하고 다양한 동작 하게 하는 게 어때")
D was stopped at step 1,450 because the being rolled into the patrolling walker. Kept on record:
- Pose: standing 19%, belly 48%, side 10%, back 22%.
- Eye time on the mirror self: 5.8%.

D2 is the same as D, but the other dog is scene_go2.Companion (NPC_WALK=2):
- Every 3–7 s it picks a behaviour: walk (curving), back, turn in place, stand still, shift its weight, or lie down and get up again.
- It keeps 0.7 m from the being and stays inside the ring.
- Its gait is steered open-loop: forward 0.17 m/s, turning about 28°/s.

Checked for 2 minutes beside a randomly flailing being, before running:
- closest approach 0.75 m;
- 1.16 m at most from the centre;
- upright 100% of the time;
- all behaviours seen.

The reads are the same as D's, plus how often the being's eye rests on the companion while it walks or lies down.
