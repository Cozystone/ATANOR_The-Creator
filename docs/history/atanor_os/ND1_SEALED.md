# ND1 — a sealed new device (version frozen 2026-11-30, nd1-v2)

Built by Claude at Astra's request ("서로 다른 어제를 산 개체가 처음 만난 같은 세계에서, 자기 경험 덕분에 쓸모 있는 행동을 더 일찍
찾아내는가"). The content (principle and possible solutions) is kept outside this repo until the first run; only its fingerprints are here.

## Shared before the run (the whole interface)
- Body: the room-body contract as in the hand devices (same senses: insides, motion, skin 20, head tilt, ear 16, eye; same 90 gestures
  legs 6 x neck 5 x hand 3), in a closed cell. Drain 1/50 per second, two insides, deaths refill and the being goes on.
- whole() = 1 - mean squared lack of the two insides (unchanged).
- Run / save surface: `SealedBody` is LeverBody-compatible - `setup(gen)`, `step(act)`, `raw()`, and the fields `busy`, `rise_in`,
  `fall_in` (now [n, 3]: reset rows with `B.rise_in[cut] = -1` as before), `pressed`, `right_now`, `rose`, `dead`, `work`, `nxt`.
  The harness must not inject sound or touch: whatever the body hears or feels comes from the device. Learning goes on as in the lives.
- Scoring fixed before any being runs: wrong accepted presses, deaths, mean whole() over the life, and trial and error after each unseen
  change (accepted presses until the first right one; changes not met before the next are counted as such). What the body did is read
  from the per-beat log, after the scores.

## Fingerprints (sealed folder D:/ATANOR-experiments/sealed/nd1, sha256)
- nd1_device.py      4d51b61ea7d7cecfb41d54e4bfaab199b865ddbb5f97e3309a58c04e37c7b6d1
- nd1_check.py       4da2ce1d3aef23a0d95e9a913954062160a0a42632e7ac8f7515098d93ae184f
- DESIGN_LOG.md      4505005351c79aa885f171c02e368a7adb282009091d5b17834ed42fa8ee2e32
- nd1_check_v2.json  c5ad510822eac61bc1bbf84a5098aefef84e0f2869928f62d48862832502821c

## Script check (no being): passed
- The body can feel the differences the device makes (several, in more than one sense).
- Its own acts change the outcome (doing nothing dies; different fixed ways of acting give clearly different wrong presses and wholeness).
- One design flaw was found by the scripts in v1 and fixed before freezing; the sealed log says what and why.

## Facts kept
1. The learner was not adjusted for this device. (I read the existing hand learner's features once before building this -
   tools/hs1_episode_motor.py features_for, 2026-11-30 - and did not open learner code afterwards.)
2. The device was not chosen by any being's score: no being has been run in it in any version.
Next: Astra fixes the beings and checkpoints (her first table: 19921, its young checkpoint, and the partner of the same birth with a
different life; why 19921 was picked is to be published). Then the content is revealed and the first run is made.

## Revealed 2026-11-30 (after Astra's lineage lock d3d73c20 and handover 71e27f93)
Sealed files copied into the repo unchanged (sha256 re-checked, all four match): tools/nd1_device.py, tools/results/nd1/{nd1_check.py,
DESIGN_LOG.md, nd1_check_v2.json}. The device's principle is in the docstring of tools/nd1_device.py; the design history in DESIGN_LOG.md.

## First-run settings (fixed before any being ran)
- Beings (Astra's lock): hs1-19921-young-completed, hs1-19921-related-150-stream224, hs1-19921-unrelated-150-stream224.
- Runner tools/nd1_run.py: each being restored whole by its own harness (matched_audio_life.run with resume), body replaced by the ND1 body,
  tick(learn=True) each beat - its active learner and all learned states its own; no sound or touch injected.
- World seed 9181 for every history (same device random stream: same switch times, mute spells and hums); start insides .75, centre,
  same heading; observation horizon 6000 beats; CPU (CUDA hidden), one thread; eye 1.1, wall cues on, V2 on; flags LEARNED_TRUST=0
  TURN_ONCE=1 (the hand recipe); run from probe-work.
- One difference recorded before the run: the young being's event learner was saved as EpisodeMotor, which has no online form; its event
  memory takes in experience as the adults' streaming learner does (experience(...)), its coefficients stay fixed. The two adults learn
  online as in their stream lives. The young therefore estimates growth plus online fitting together.
- Successors saved as nd1-young, nd1-related, nd1-unrelated (new names). A 30-beat smoke run of the young (not saved, not scored) checked the runner.

## First run result (2026-11-30)
Deviation (mine): the settings fixed 6000 beats, but the runs were launched without the length and lived 3000 (the runner's default).
Before any score was looked at, each being was resumed from its whole saved state (device schedule, pending outcomes, random streams
carried in the save) for the remaining 3000 (successors nd1-<label>-6000); the scored life is the two halves joined (tools/nd1_score.py).
Four measures (6000 beats each; same device stream; denominators = accepted presses):
| life | wrong / accepted | deaths | mean whole | changes met / not met | presses to first right after a change |
|---|---|---|---|---|---|
| young (19921) | 308 / 469 (.657) | 51 | .7205 | 12 / 0 | 10.58 |
| related adult | 229 / 464 (.494) | 25 | .7815 | 13 / 0 | 1.92 |
| other-life adult | 157 / 465 (.338) | 19 | .8537 | 12 / 1 | 2.92 (+1 change unmet after 2 presses) |
By thirds (wrong share): young .573 -> .737; related .355 -> .584; other-life .310 -> .247.
Reading: growth helped by every measure (both adults far ahead of the young). The question asked - does the RELATED life find useful
action with less trial and error - is not supported: the other-life adult was better on wrong presses, deaths and wholeness, the related
adult only on presses to first right after a change (1.92 vs 2.92) and on no unmet change. The related adult got worse as it lived on
in the device; the other-life adult got better.
Behaviour (read after the scores): all three moved a hand on nearly every busy beat (5229-5307 touches), so touching was not a rare
deliberate act. Next press on the lever that had felt firm: other-life .809 (340), related .688 (295), young .603 (229). Changing lever
after the answer sound - after the "right" sound / after the "wrong" sound: other-life .144 / .358 (stays when right, leaves when
wrong), related .304 / .389 (hardly different), young .144 / .091 (reversed). Head turning during the hum was lower than otherwise in
all three (.11-.13 vs .20-.23): the hum was not used. No route was given; the other-life adult used two of them most.
Limits: one selected lineage (19921, chosen after 7/8), one world stream, three paired histories - not replicates; the young's event
coefficients were fixed (no online form) so young vs adults mixes growth and online fitting; the run was made in two halves (above).

## ND1-S diagnostic (after the first run; not a gate): does each being USE the answer sound?
tools/nd1_swap.py: each being after its 6000 ND1 beats lives 1500 more (not saved); at every accepted press that sounded "right" or
"wrong" the whole life is forked - KEPT as heard, SWAPPED with only the answer sound replaced by the other - each branch to its next
accepted press. Replays reproduced every marked press (0 divergences in 246).
| being | pairs | next press changed by the swap | leave after "right": kept / heard as wrong | leave after "wrong": kept / heard as right | next press right: kept - swapped [95% CI] |
|---|---|---|---|---|---|
| young | 84 | 0 | .058 / .058 | .125 / .125 | .000 |
| related adult | 65 | 26 | .351 / .324 | .464 / .429 | .000 [-.154, .154] |
| other-life adult | 85 | 26 | .226 / .283 | .375 / .344 | +.071 [-.047, .188] |
Reading: the young does not let the answer sound into its next choice at all. The related adult does (a third of its next presses
change) but not in a useful direction - the sound moves its hand without meaning. The other-life adult moves the right way in both
swaps (leaves more when a "right" is heard as "wrong", less when a "wrong" is heard as "right") and is more often right with the true
sound, but the gain is small and its interval includes zero. So the first run's "stays after right, leaves after wrong" in the
other-life adult is only partly carried by the sound itself; the outcome (rise) and the touch, which agree with the sound, carry the rest.
Correction to my first-run reading: "used the answer sound most" overstated it - it is the only one whose use points the right way.

## ND1-T diagnostic (after the first run; not a gate): does each being USE what its hand feels?
tools/nd1_touch_swap.py: forked at each accepted press; SWAPPED inverts every firm/soft lever touch until the next accepted press.
| being | pairs (with touches) | next press changed | next press right: kept / swapped |
|---|---|---|---|
| young | 92 (11.3 touches each) | 0 | .620 / .620 |
| related adult | 68 (9.6) | 0 | .603 / .603 |
| other-life adult | 94 (11.3) | 2 | .628 / .606 (+.021 [0, .053]) |
No being lets what its hand feels into its choice of lever (2 changes in 254 pairs). CORRECTION to my first-run reading: the other-life
adult's "next press on the lever that felt firm .809" was not use of touch - the firm lever is the working lever, and it pressed the
working lever for other reasons.
What does separate the three (from the logs): how often they change lever between presses - young .120, other-life .231, related .358;
leaving a lever that had just been right while the wiring stayed: young .142, other-life .166, related .332. The young sticks (slow after
a change: 10.6 presses), the related adult is restless (fast to a first right after a change, 1.9, but many needless switches), the
other-life adult sits between (fewest wrong presses overall). So ND1's ordering is carried by a persistence-versus-switching balance
and the delayed outcome, not by the device's early information (touch none; answer sound weak, one being). No being found a checking act.

## Why touch could not reach the choice (code reading, no run)
The beings' fast within-life hand path is the event learner (tools/hs1_episode_motor.py): its memory key is `hear(x)` -> `x[0, ear_slice]`
only (acoustic_key = trace of the ear), and it proposes among hand candidates. What the hand feels (skin place 19) enters x and so the
slow mind, but no fast path compares it across moments. So ND1's touch route was structurally out of reach of fast learning, and the
answer sound was reachable only through that ear-only organ. This is the "comparison fixed by the developer" Astra named, now seen to
narrow the SENSE as well as the act. Next design question (not a fix): a fast state over the being's whole sense vector - the kind MR1
shows can carry a first outcome into the second choice - so that whichever sense a new device speaks through can reach the choice.
