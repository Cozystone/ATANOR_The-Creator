# G1 growing up in stages (scene_g1grow.py, SCENE=g1grow) - 2026-12-14

Founder:
- "우리가 너무 급했나? iCub나 CB2 같은 아기형으로 기고 걷고 이렇게 해야 하나 쟤가 몸이 너무 크니까"
- "G1로 단계부터"

The diagnosis: the problem was skipping stages more than the body's size. We stood a seated being up and asked it to walk. Infants go:
lie → roll (4–6 months) → sit (6–8) → crawl (8–10) → pull to stand → walk (around 12). Postural learning is posture-specific
(Adolph 2000).

## One life, five stages

The being is the same one throughout (CARRY practice_state_g1d_life.pt, with its memory). It lives free on the open floor and starts
on its back.

| stage | support when switched on | gate (to move on) | cap |
|---|---|---|---|
| lie | none (nothing holds a newborn up) | rolled over by itself twice | 1200 |
| sit | strings turn its trunk upright | upright ≥ 60% of the last 200 moments, support ≤ 30% | 1500 |
| crawl | strings hold it chest-down on hands and knees (torso 0.40 m); 30% → 10% of its weight | 1 m net travel in 100 s, in posture ≥ 50% | 800 |
| stand | strings lift it to standing; 50% → 15% of its weight | standing ≥ 60% of the last 200, support ≤ 30% | 1200 |
| walk | standing, plus scene_g1walk's assist-as-needed gait help | — | rest of life |

**Support** is two of its own acts, "버팀 켜기" and "버팀 끄기" (189 acts). Within a stage, support fades from 100% to 25% over the
stage's first 600 moments. A help spell switches support on for it, through its own act, only after it tries a leg act. Help spells
are 60% of moments at a stage's start, fading over 800.

**Rhythm.** Its rhythm acts are the same in every stage, but the shape follows the posture:
- **crawl:** a whole crawling pose with opposite arm and leg together. It is drawn by hand, since there is no recorded crawling for
  the G1.
- **upright:** real people's gait (LAFAN1).

The same "rhythm" act meaning "go" across postures is the cross-body idea in small.

## New innate senses

| sense | where | what it reports |
|---|---|---|
| soles | 4 per foot | pressure |
| pain | one channel | a sudden hard knock of head, trunk, arms or thighs on the floor (force jump over its slow level, per body weight), fading over ~1 s |

## Saving

The being is saved at each stage reached or capped: practice_state_<TAG>_<stage>_<reached|capped>.pt. A mid-life restart loses
nothing past the last stage.

## Checks (12-14)

- **Fast run (caps × 0.05):** lie → sit → crawl → stand → walk in order, with a save at each.
- **Root point.** Fixed: it was 0.79 m off the pelvis, which made a spinning body look like 40 m of "travel" and made the window
  follow an empty point. The root is now the pelvis.
- **Crawl.** Strings plus rhythm put it on knees and hands (torso 0.30 m, chest down), with no spin and no warnings. But it does not
  move forward yet: 0.09 m in 10 s with two swing shapes. Crawling is posture practice for now, and its gate will likely cap.
  Propulsion is open.

## Later body

iCub in MuJoCo with full-body skin and two eyes: github.com/event-driven-robotics/neuromorphic_body_schema (via the founder's link,
robotology discussion #733). It is work in progress and was reported to "explode" at startup.

## The first growing life (12-14, 19:51–20:48, 8,000 steps, seed 12): what happened

| stage | result | at |
|---|---|---|
| lie | capped | 1,200 |
| sit | reached | 422 |
| crawl | reached | 411 |
| stand | reached | 575 |
| walk | the rest of life | — |

The being was saved at each stage.

**lie.** It never rolled over (0 rolls). It took 44 knocks while flailing.

**sit.** It switched support on itself; help made 1 act for it. It sat upright 95 of 106 s. Pain over-counted here: 176 "knocks"
were its pelvis bouncing on the floor, not falls. Seat contact should be excluded from pain next time.

**crawl.** On hands and knees the whole 106 s with support on, moving about 2 cm/s, which was enough for 1 m in 100 s. Whether this
was alternating limbs or knees sliding was not checked.

**stand.** Standing 82 of 144 s, support ≤ 30%.

**walk** (about 2,000 s):
- it switched its rhythm on itself 3 times and walked about 330 s on its own rhythm, against 111 s of help;
- it got 22 m from the stage start by 4,000 steps; later it wandered back;
- it switched support off itself at times and fell: 283 knocks over the stage.

| walk stage | standing | single support | foot lift |
|---|---|---|---|
| first third | 351 of 444 s | 62% | 8.0 cm |
| last third | 394 of 444 s | 36% | 7.9 cm |

It stood more but stepped less as support settled at its floor (25%).

**What it shows.** The staged order works mechanically, and it reaches sit, crawl and stand quickly with support. Its own use of the
rhythm grew. It never learned to roll, and with support at 25% its gait got shuffly. Nothing yet makes it prefer staying up to
falling (no value; V1).

Next: the hands stage (H1), carried from practice_state_g1grow_life.pt.

**Carry note (12-14 ~21:30).** After soles and pain were added, carry matched touch by position, which no longer lined up. So the growing life started from practice_state_g1d_life.pt with only 72/288 senses joined: its touch and inner-ear weights started fresh rather than carried. The hands life carried from the growing life with the same layout, so that carry was whole. Carry now matches touch and inner senses by name, and saves the names. Check: g1d 281/290, hands 279/288, g1grow 279/288; the 9 unjoined are the new soles and pain.
