# FE1 - what grew in the free life? (registered 2026-12-01, before any run)

Founder 2026-12-01: "시간이 오래 지나며 뭔가 새로 발생한 건 있어? 확인 자체가 안되면 은유적으로 그걸 확인해볼 요소를 넣어줘. 우리가 기대한 창발".
The free life of 19921's other-life adult (beings/free-view-nd1-unrelated) has only running counts. Those cannot say whether anything
grew: balls gathering where it stays could raise the push count by themselves. FE1 puts the same being at three ages into the same
world from the same start, and adds two world-side probes for the emergence we hoped for. World side only. The mind, its choice and its
learning run exactly as in the free life (tools/a2_view.py loop: choose, after, learn/rest every 1000 beats, no lack). Nothing is scored
or felt; whole() is untouched.

Correction to my own report the same day: the 1.4 -> 16.4 pushes/1000 table in FREE_LIFE_S3E.md belongs to the s3_e copy's free life,
not to this being. This being's own counts: 127,000 beats -> 1,576 pushes, 44 lamp switches; 288,000 -> 4,512 and 129.
So pushes/1000 = 12.4 then 18.2, and lamp switches/1000 = 0.35 then 0.53. Lamp use did not fade.

## Ages (the same being; sources read only, never written)
- A0: beings/nd1-unrelated-6000 - right before the free life (0 free beats).
- A127: beings/lesson-19921-base - 127,000 free beats (hash-checked copy).
- A288: beings/fe1-288k - a copy of the live save at about 288,000 free beats, taken right after a whole save.

## Worlds
The free room (24 x 24, pillars, half wall with a gap, a nook; 3 heavy balls, 3 light bouncing balls, 2 wanderers, 2 lamps).
- W-home: toys placed by seed 9104, as in the free life.
- W-new: the same room, toys placed by seed 25401 (an arrangement no age has seen).
Each run lasts 6,000 beats from the free life's start place. Torch seed 26101 for every run. No seal seed is used.

## Phases and probes
1. Beats 0-2,000, baseline. Plain free room. Measures: pushes, lamp switches, knocks, distinct cells visited.
2. Beats 2,000-6,000, probes.
   - **New thing.** Every 500 beats something appears 3 cells ahead, in view. It alternates between a NEW kind (a colour never
     seen in any life, pushable like a heavy ball) and a FAMILIAR kind (a heavy ball). W-home starts with new, W-new with familiar.
     That gives 4 + 4 appearances per run. The thing is taken away after 400 beats.
     Measures in the 400 beats: touched or not, beats to first touch, beats within 2 cells, and beats in view (within ±45° of
     heading and 8 cells; occlusion not checked).
   - **Broken consequence.** Each touch of any thing gives no consequence with probability .5 (a seeded draw): a ball does not
     move, a lamp does not switch. Otherwise the thing behaves normally. Measures after each touch: was the same thing touched
     again within 10 beats; was any thing touched within 10 beats; beats spent within 1 cell of it in those 10 beats.

## Markers (what would count as the hoped-for emergence)
- M1, novelty over familiarity: (new - familiar) in touch rate and in beats near/in view. Registered hope: the gap grows from A0 to
  A288, in both worlds. A being that has lived long among balls should treat a ball as old and a new kind as new.
- M2, a broken consequence is noticed: (broken - normal) in same-thing re-touch within 10 beats. A moved ball rolls away, so normal
  touches have a mechanical disadvantage here. The marker is therefore the change of this difference with age (A288 vs A0), not its
  size at one age.
- M3, the free life itself: baseline pushes / lamp switches / cells per 1000 beats at each age in the same world. This is the clean
  version of the running counts, without gathered balls.

Verdict words, decided now: "grew" if a marker moves the hoped way from A0 to A127 to A288 in both worlds; "changed" if A288 differs from
A0 in both worlds but not monotonically or not in the hoped direction; "not shown" otherwise. One being, one run per age and world: this
is an observation of one life, not a population result. No consciousness claim.

Runs one at a time (the 8769 viewer and Astra's processes are on the GPU). Tool: tools/free_probe.py; reader: tools/free_probe_read.py;
results: tools/results/fe1/.

## Result (2026-12-01, six runs, all completed, no deaths; tools/results/fe1, read.json)

| | A0 home | A127 home | A288 home | A0 new | A127 new | A288 new |
|---|---|---|---|---|---|---|
| M3 baseline pushes / 1000 | 1.0 | 2.0 | 1.5 | 2.0 | 4.0 | 0.0 |
| M3 baseline cells (2,000 beats) | 191 | 125 | 199 | 178 | 186 | 114 |
| M1 touched: new / familiar (of 4 each) | 2 / 1 | 2 / 2 | 1 / 1 | 0 / 2 | 0 / 4 | 2 / 2 |
| M1 beats near: new / familiar | 113 / 39 | 67 / 49 | 46 / 88 | 21 / 49 | 65 / 187 | 111 / 23 |
| M2 same-thing re-touch: broken / normal | .75 / .57 | .76 / .78 | .85 / 1.00 | .81 / .67 | .83 / .29 | .93 / .93 |
| M2 difference | +.18 | -.02 | -.15 | +.14 | +.55 | +.01 |
| touches in the probe phase (not registered) | 19 | 30 | 69 | 30 | 19 | 100 |

Verdicts by the registered words:
- M1 (new over familiar): not shown. No consistent direction between worlds or ages.
- M2 (a broken consequence noticed): changed, against the hope. A288 is lower than A0 in both worlds (+.18 -> -.15, +.14 -> +.01).
  The oldest age touches the same thing again whether or not it answered.
- M3 (the free life itself): not shown. From a fresh start every age pushes 0-4 times per 1000 beats, far below the 12-18 of the live
  life. The live life's rising count is therefore mostly the situation it lives in (things gathered where it stays), not a carried
  disposition.

Not registered, reported as observation: the oldest age touches 3x more once a thing is in front (69 and 100 against 19 and 30 at A0),
almost all in one long run each. In the home world it pushed a heavy ball along the top wall from x=7 to x=20 (59 touches, 32 of them
withheld). In the new world it pushed the NEW thing into the top-right corner along the same wall and kept on pushing it there (94
touches over 213 beats, 57 withheld). Reading: walking along a wall with a thing ahead, it carries the thing and keeps going. That is
persistence that does not check the consequence. It is not curiosity, and not play with the thing. This matches ND1's
persistence-versus-switching finding.
Three lines - developer gave: two probes in a copy of the room. Being got in its life: 289,000 beats of free life. Carried: more
persistence with a thing in front; no novelty preference, no sign of noticing a broken consequence.
