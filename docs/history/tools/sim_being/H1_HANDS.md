# H1: the hands stage - does it come to reach, touch and grasp things? (registered 2026-12-14, before the run)

Founder 12-14:
- "핵심적으로 손을 써 본 적이 적고 쓸 줄 모르는 듯. 나중에 환경 고정하고 손가락이랑 손만 집중 공략해 볼까"
- "응 이어서" (after the growing life)

## World (scene_hands.py, SCENE=hands)

- **Body.** The seated infant G1 of scene_g1d: Dex5 hands with 94 touch patches each, palm grasp reflex, fatigue, soles and pain.
- **Fixed.** The cart no longer drives (no wheel acts; held still): 167 acts.
- **Tray.** A high-chair-style tray over its lap, top at 0.55 m, 0.18–0.46 m in front of it, with a low rim. It was placed from
  measurements: shoulders at 0.85 m, knees at 0.42 m, an arm reaches about 0.45 m.
- **Toys.** Four, 0.35–0.42 m from a shoulder: a block, a ball, a rattle and a ring.
- **Put back.** A toy that falls off is put back on its spot after 4 s.

Nothing tells it to touch them, and there is no reward. Its drive is unchanged: learning progress + own-effect + eye-head pull +
noise.

**Being.** Carried from the end of the growing life (practice_state_g1grow_life.pt), with its memory. 3,000 steps (12.5 min lived).

## Logged per row (observer only)

- seconds each hand touched a toy;
- seconds of a grasp: thumb plus at least two other finger links of one hand on the same toy;
- seconds of a lift: a grasped toy above the tray;
- how far toys moved;
- toys dropped.

**Checked:** a block dropped onto the right hand was logged as touch (1.0 s) and grasp (0.44 s; the palm reflex curled the fingers).

## Reads (an observation stage, not a gate)

Compare the first third of life with the last third:
1. touch time (either hand): last ÷ first ≥ 1.5;
2. grasp time: last > first, and last > 0;
3. lifts: any at all.

Reported as numbers, whatever they show. If touching does not rise, the likely reasons are the same as V2's: too few hand acts to
string together, and no value that makes a good outcome repeat. That would send the work back to V1.

**Start note (12-14 20:5x).** The first start failed at load: the carry code assumed the old being had no rhythm or support acts. It was fixed so those acts are saved and matched by name; the growing-life saves were patched with their act names. The grown being then carried 167/167 acts and 288/288 senses, with 900 long-term + 256 recent glimpses.

## Read (12-14 20:50–21:10, 3,000 steps)

| third of life | touch L/R (s) | grasp (s) | lift (s) | toys moved |
|---|---|---|---|---|
| first | 0 / 0 | 0 | 0 | about 1 m, not by its hands |
| middle | 0 / 0 | 0 | 0 | — |
| last | 0 / 0 | 0 | 0 | — |

**It never touched a toy.** All three reads are nil.

- Its hands were seldom in its own view; often in no recent row at all.
- Arm acts were about 17% of its choices.
- Forward shoulder movements were few: 23 in the first 1,000 steps.
- Some arm muscles stayed worn out (fatigue at its maximum).

**Reading.** With toys within reach, nothing brought its hands to them, and with no touch there was nothing to learn from. This is
the same gap as V2 and the late walk stage: no value that makes a found outcome repeat, and nothing that draws its hand toward what
its eye is on. Next: the V1 diagnosis.
