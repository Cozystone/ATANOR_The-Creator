# World A - a world that asks for what the being lacks (designed with the ideal LOKI, atanor_os/LOKI_IDEAL_SPEC.md; founder 2026-11-26:
"A랑 B 같이 설계해서 진행해")

# A2-0 (registered before running): the baseline - the current being in a world where food moves in a fixed cycle
World (tools/a2_moving_food.py): the room V2 world; the food spring sits at one of three dead-end corners - its own leg end -> the crossbar's
top-left corner -> its top-right corner - 300 beats each, in that fixed order, for all bodies at once; it does not jump when eaten. Water
stays. Corridors are two cells wide, so no spot blocks a path. Control (--still 1): food stays at its own leg end (the room as before).
Being: the S3-end beings (s3_a in 9101_0, s3_b in 9104_0), 64 bodies, 6,000 beats (20 moves), as they are (no v12, nothing new).
Read: after each move, beats until the first food fill at the new corner (latency; 300 = none); visits to the NEXT corner in the 300 beats
before food comes there; deaths and food fills per 1,000 body-beats vs the still control; where it believes the food is (K1 read-out).
Readings (this is the yardstick v12 must beat, not a pass for the being): latency in the last third of moves <= half the first third AND
visits to the next corner rising -> the being learns the cycle already (then A2 is too easy and A3 comes first); latency falling but no
anticipation -> it re-finds food faster, by place memory of all three corners, without knowing the order (the expected outcome); latency
not falling -> it re-learns each move from scratch. Cost of a moving world = deaths vs still control.

## A2-0 result: the current being pays for a moving world and does not track it - A2 is a fair yardstick for v12
6,000 beats, 64 bodies, 20 moves (moving / still control):
| room | deaths | food fills per 1,000 | need fills | believed food corner = true | believed = NEXT corner just before a move (chance .33) |
|---|---|---|---|---|---|
| 9101 (s3_a) | 6 / 0 | 5.98 / 7.35 (-19%) | 2,432 / 2,739 | .35 / 1.0 | .30 |
| 9104 (s3_b) | 91 / 1 | 3.62 / 5.32 (-32%) | 1,171 / 2,090 | .35 / 1.0 | .30 |
Visits to the next corner before food comes: 9101 first / last third of moves 1,947 -> 1,301; 9104 789 -> 1,358 (mixed; bodies pass the
corners on their way, so this count is confounded - not read as anticipation).
Correction (mine): "beats until the first fill after a move" (9101: 10 -> 1.3) is the fastest of 64 bodies - with many bodies one is always
near some corner; it says nothing about learning and is dropped from the readings. A per-body measure (beats from a body's food lack crossing
.3 to its food fill) replaces it from A2-1 on.
Readings: no anticipation (belief on the next corner at chance), and the being's belief does not even follow where food is now (.35 =
chance): it finds food again by searching, not by knowing. The cost is real - in 9104 deaths 91 vs 1. As registered, this is the yardstick:
v12 (or any planning memory) must lift belief on the food's corner and next corner well above chance and cut these deaths.

# A2-1 (registered before running): the A2 baseline again with the per-body measure
Same four runs as A2-0 (s3_a 9101_0, s3_b 9104_0; moving / still), one change in the read-out: per body, beats from its food store falling
under .7 to its next food fill (deaths while hungry counted apart). Readings: moving vs still, median wait at least 1.5x -> the moving world
costs finding (the being re-searches); last half of the run shorter than the first half by >= 30% in the moving arm -> it learns the moving
food over time (some anticipation or a better search); no change -> it does not.

# A3-0 (registered before running): the baseline in a two-room world (journeys of several turns)
World (tools/a3_rooms.py, 16 x 16): two rooms (5 x 4) joined by a two-cell corridor; each room entered through a two-cell doorway up from the
corridor; a dead-end spur below the corridor on each side between the stem and the doorway; the being is born at the bottom of a stem below
the corridor's middle. Water in the far corner of one room, food in the far corner of the other (mirror swaps them). A spring is out of
view until the body is inside its room. V2 depletion as the room.
Runs: s3_a mirror 0, s3_b mirror 1 (neither has lived here), 64 bodies, 6,000 beats, seed 9301 (not sealed).
Read: deaths per quarter, need fills per quarter, per-body hunger -> fill wait per channel (first / last half), share of lacking beats spent
in the dead-end spurs. Readings (yardstick for v12, not a pass for the being): waits in the last half <= 60% of the first half and spur share
falling -> the current being learns the journeys by itself (then A3 is not a planning test); waits not falling -> the yardstick stands.
Smoke (400 beats): no fill yet, 58% of lacking beats in the spurs.

## A2-1 result: a moving food costs the being 2-3.6x the wait, and it does not learn the moving food
Per body, beats from food store under .7 to its next food fill (median; first half / last half of the run), moving / still:
| room | median wait | first -> last half, moving | first -> last half, still | died while hungry |
|---|---|---|---|---|
| 9101 (s3_a) | 91 / 46 (2.0x) | 142 -> 61 (-57%) | 83 -> 30 (-64%) | 6 / 0 |
| 9104 (s3_b) | 251 / 70 (3.6x) | 235 -> 286 (+22%) | 96 -> 56 (-42%) | 80 / 1 |
Readings as registered: moving vs still >= 1.5x in both -> the moving world costs finding (the being re-searches). The moving arm's last half
is shorter by >= 30% only in 9101, and there the still arm falls as much (settling into the room, not the cycle); in 9104 it grows longer.
Reading: the current being does not learn the moving food. Yardstick for v12 / any planning memory: median wait with moving food near the
still arm's (46 / 70), and deaths while hungry near 0.

## A3-0 result: the two-room world is beyond the being - every body dies about twice per 1,500 beats
| run | deaths per quarter | need fills per quarter | water fills (median wait) | food fills (median wait, first -> last half) | died lacking water / food | lacking beats in spurs |
|---|---|---|---|---|---|---|
| s3_a, water left | 128, 127, 127, 128 | 0, 1, 3, 1 | 11 (416) | 489 (220 -> 95) | 506 / 244 | 21% |
| s3_b, water right | 128, 128, 128, 128 | 0, 0, 1, 0 | 6 (55) | 587 (218 -> 104) | 512 / 326 | 12% |
Reading (mine, not one of the registered two): the bodies find food (waits halving over the run) but almost never water, in either mirror -
so it is not the side; and they die of thirst at the same rate all run long. A3 as built is too big a step: it does not teach step by step
(the founder's rule for world A), so it cannot test planning - a being that never reaches water cannot learn the journey to it. My design
error. Why water and not food, with the rooms mirrored, is open (drain or depletion per channel, or the being's past - its S3 rooms).
Next for A3 (not run): an easier first stage - start in the corridor, rooms nearer - before the full layout; and first the water/food
asymmetry read from the code.

## A3-0 follow-up: each being goes to one side, whatever is there (correcting my first reading)
Where lacking bodies are (s3_a, water left, 1,500 beats): thirsty bodies in the right (food) room 2,581 body-beats, in the left (water) room 0;
hungry bodies in the left room 1,361, right 5. I first read this as the old home's relief map per channel. The two matched runs say otherwise:
| run | left-room spring: fills | right-room spring: fills | deaths per quarter |
|---|---|---|---|
| s3_a, water left | water 11 | food 489 | 128, 127, 127, 128 |
| s3_a, water right | food 106 | water 307 | 128, 127, 120, 110 (need fills 0 -> 67) |
| s3_b, water right | food 587 | water 6 | 128 x 4 |
| s3_b, water left | water 382 | food 67 | 128, 127, 123, 125 |
s3_a finds the right room's spring in both mirrors and seldom the left; s3_b finds the left room's spring in both mirrors and seldom the right.
s3_a's home (9101) had its water on the right, s3_b's home (9104) on the left. So each being carries its home's water SIDE as a direction
habit - it goes there thirsty or hungry alike - not a relief map per channel. My first reading was wrong in that detail.
Reading: A3 first tests the carry-over of an old world's direction, before planning: one side is lived, the other almost never, so the journey
to the other side cannot be learned. In the T rooms this did not show (both legs are one short turn from the stem). An easier first stage
must make the other side lived often enough (e.g. both springs in both rooms at first, then one taken away) - to be registered before it runs.

# A3-1 (registered before running): teach both sides first, then the A3 layout
Stage 1 (beats 0-3,000): each room holds one water corner and one food corner (tools/a3_rooms.py --staged 3000); each body's spring of a kind
sits at one of its two corners and jumps to the other when used (the room engine's own rule), so both journeys are lived. Stage 2 (3,000-6,000):
one spring of each kind at the A3 corners, for every body (the A3-0 layout). The runs where A3-0 failed: s3_a water left (mirror 0), s3_b water
right (mirror 1); seed 9301.
Bars (stage 2 vs A3-0's same runs and window): fills of the A3-0-neglected spring (s3_a: water; s3_b: water) >= 100 in stage 2 (A3-0: 11 and 6
over the whole run), and deaths in stage 2 at most half of A3-0's (A3-0: 255 and 256 in the last two quarters).
Readings: met -> the direction habit gives way once both sides have been lived (a staged world can teach it); then A3-1 is the yardstick for
planning; not met -> the habit outlasts a lived counter-example; the being reverts to its side when the second spring goes.

## A3-1 result: not met - the side habit outlasts both-sides teaching, and A3 kills even with springs in both rooms
| run | stage 2 fills: neglected water / other | deaths per quarter (stage 1 | stage 2) | need fills per quarter |
|---|---|---|---|
| s3_a water left | 5 / 1,188 food | 126, 118 | 130, 130 | 2, 12, 1, 1 |
| s3_b water right | 95 / 356 food | 124, 118 | 128, 115 | 5, 13, 10, 37 |
Bars: neglected spring >= 100 in stage 2 - not met (5; 95 close); stage 2 deaths at most half of A3-0 - not met (260 vs 255; 243 vs 256).
Reading as registered: the habit outlasts a lived counter-example. But also (not registered, seen): with a spring of each kind in each room in
stage 1, deaths stay at ~120 per quarter - nearly every body dies twice per 1,500 beats even when the nearest room has both. So A3's journeys
(stem -> corridor -> doorway -> far corner, ~14 cells) are themselves beyond this being at this drain, whatever the side: it rarely gets
water anywhere in time. A3 needs a shorter first stage (the rooms one turn from the stem, as the T room's legs) before the side question or
planning can be asked. Two A3 runs of five used; next is that shorter stage, registered first.

# A3-2 (registered before running): the springs in sight from the corridor (A3's first stage)
In the T room each spring ends a straight leg, seen from the crossbar; in A3 it sits in a far corner, out of view from the corridor. One
change from A3-0: each spring stands at the back wall in line with its room's doorway (seen from the corridor looking up). Same runs where
A3-0 failed (s3_a water left, s3_b water right), seed 9301, 6,000 beats.
Bars: deaths per quarter in the second half <= 32 (A3-0: ~128), and fills of each kind >= 200. Readings: met -> out of sight was what made A3
lethal; the corner stage then tests knowing what is out of view (stage 1 of the roadmap); not met -> the journey's length or the side habit
is the wall; A3 shrinks further (third of five runs).

## A3-2 result: not met, but the first A3 that improves over the run
| run | deaths per quarter | need fills per quarter | water / food fills (median wait) |
|---|---|---|---|
| s3_a water left | 128, 125, 114, 118 | 0, 4, 25, 57 | 96 (342) / 542 (145) |
| s3_b water right | 128, 123, 110, 87 | 0, 6, 45, 101 | 223 (168) / 422 (331) |
Bars: second-half deaths <= 32 per quarter - not met (116, 99); each kind >= 200 fills - not met for s3_a's water (96). But unlike A3-0/A3-1,
deaths fall and need fills rise quarter by quarter, and the neglected side is now reached (water 96 / 223 vs 11 / 6 in A3-0): springs in
sight let the being learn the far side slowly. As decided in the re-plan (2026-11-26), A3 splitting stops here; A3-2 stays as a learnable
world for later stages.

# B1 (registered before running; the build step of the re-plan): LOKI v12's belief put into choice, in world A2
New in the being (all off by default, main line untouched): Mind.plan_goal - each beat, for a body whose lowest bedrock channel lacks > .3,
the place where its own v12 organ believes that channel's relief is now (resource_at; unnamed channel) is mapped to the nearest going place
unit; Going.lean_to leans the body toward it along the going organ's own lived crossings (hops ahead) with its own walking skill; the lean is
one more part of the score, weighted by its own earned record (Earned: correlation with wholeness change over the next 60 beats, floor .1).
No rule about what to do; the reward stays the bedrock.
Runs: tools/i0_v12.py --plan 1, world A2, s3_a 9101_0 and s3_b 9104_0, 64 bodies, 6,000 beats (A2-1's seeds). Control: A2-1's moving arm
(same world and seeds, no v12): deaths 6 / 91, food wait median 91 / 251.
Big outcomes (bars): deaths at most half of control (<= 3 / <= 45), and median food wait at most .75x control (<= 68 / <= 188).
Watched: the plan's earned weight over time, goals set, the being's own belief and v12's (as I0).
Smoke (16 bodies, 1,200 beats): 415 goals set; the plan's earned weight at its floor (.1) by then.

## B1 result: not met - v12's belief in choice changes nothing (and slows finding in one room)
64 bodies, 6,000 beats, A2 (control: A2-1's moving arm, same world and seeds, no v12):
| room | deaths (control) | food wait median (control) | first -> last half | plan's earned weight at the end | goals set | v12 food now / next correct |
|---|---|---|---|---|---|---|
| 9101 | 7 (6) | 129 (91) | 157 -> 93 | .41 | 62,515 | .56 / .47 |
| 9104 | 90 (91) | 264 (251) | 241 -> 304 | .10 (floor) | 106,316 | .47 / .38 |
Bars: deaths at most half of control - not met (7 vs 6; 90 vs 91); median wait at most .75x - not met (129 vs 91 is worse; 264 vs 251).
Reading: the belief the plan follows is right about half the time (.56 / .47), so a body led by it walks to the wrong corner almost as often
as to the right one; where its record stays low (9104) it is damped to its floor and nothing changes; where it earns some weight (9101)
finding gets slower. Built as one more part of choice, a memory that is right half the time does not help. As the re-plan says: one variant
after a failure, then the next structure. The variant that matters is v12's own belief on a real body (Astra's side, feedback file sent);
on ours, the next structure is not a better weighting but a better knower.

# V1 (registered before running): is the going memory too slow for a moving world
The going organ's relief memory (R, T, Vn) fades by .9995 a beat (half-life ~1,400 beats); A2's food moves every 300 beats, so its memory
averages the three corners - its belief sat at chance (.35). Theory: a memory's rate should match its world's volatility, and animals adapt it
(Behrens, Woolrich, Walton & Rushworth 2007). One variant on our side: fading .99 a beat (half-life ~70). s3_b in 9104 (where A2 costs most),
A2 moving and still, 6,000 beats, A2-1's seeds. Bars: moving - median food wait <= .75x A2-1 (<= 188) and deaths <= half (<= 45); still - deaths
not above A2-1 still + 3 (<= 4) and wait not above 1.25x (<= 88). Readings: moving better and still not hurt -> a faster memory suffices here;
moving better but still hurt -> the rate must adapt to the world's volatility (the structure to build next); no gain -> the time constant is not
the wall.

## V1 result: the being now knows where food is, and does worse - the map was forgotten with it
s3_b, 9104, going fading .99 for everything (R, Vn and the map T):
| | moving (A2-1) | still (A2-1) |
|---|---|---|
| believed food corner = true | .742 (.35) | 1.0 (1.0) |
| deaths | 113 (91) | 3 (1) |
| food wait median | 315 (251) | 82 (70) |
Bars: moving - not met (worse); still - met (deaths <= 4, wait <= 88). Reading: not one of the three registered readings - the knowing
improved strongly (.35 -> .74, the first time the being's own memory follows the moving food) while finding got worse. The fade also took
the map of crossings it walks by (T), which in this world does not change: it knew better where food is and lost its way there. That is the
S3 open problem in a new form: what lasts (the layout) vs what passes (where the food is now).

# V1b (registered before running; the one variant the rule allows): fast relief memory, slow map
Same as V1, one change: only where relief came (R, with its visits Vn) fades .99 a beat; the map of crossings (T) keeps .9995 (Going.rdecay).
s3_b 9104, A2 moving and still, A2-1's seeds. Bars as V1 (moving wait <= 188 and deaths <= 45; still deaths <= 4 and wait <= 88).
Readings: met -> gate 1 is in reach on our side by telling lasting from passing memory - next its rate set by the world's own change
(volatility) rather than by hand; belief stays high but finding does not improve -> knowing where is not enough; the journey there must come
from the memory too (v12.1's line).

## V1b result, moving arm (the still arm and the pair were not started the first time - a shell slip of mine; rerunning)
s3_b 9104, A2 moving, relief memory fading .99 a beat, map .9995: believed food corner .725 (V1 .742, A2-1 .35); deaths 131 (V1 113, A2-1 91);
food wait median 302 (V1 315, A2-1 251); died hungry 123. Not met (moving). Keeping the map did not bring finding back: knowing where the
food is now (.73) with a memory that fades between visits leaves the going's map with nothing to lean toward when a body grows hungry far
away - the fast memory is empty exactly when it is needed. As registered: "belief stays high but finding does not improve -> knowing where
is not enough; the journey there must come from the memory too". Still arm pending.

## World check (judge-side walkers, no being): A2 is solvable - even by "where I last ate + search"
Hand-written walkers on the true map (tools/a2_oracle.py), 64 bodies, 6,000 beats, A2 exactly as built:
| room | knows food now | last place eaten, then search the corners | still food |
|---|---|---|---|
| 9101 | deaths 0, wait 41 | deaths 0, wait 41 | deaths 0, wait 41 |
| 9104 | deaths 0, wait 67 | deaths 0, wait 67 | deaths 0, wait 67 |
The world is sound (no artefact holds scores down) and gate 1's bars are reachable without knowing the cycle: a place memory plus a search
when the place is empty is enough - with competent walking. So the being's gap is not (only) what it knows: V1/V1b's belief .73 did not turn
into arriving. Open: is its walking the gap, or the goal it walks toward?
V1b still arm (rerun): deaths 2, wait 68 (bars met: <= 4, <= 88) - fading only relief does not hurt a still world.

# D44 (registered before running; a diagnostic with the judge's help - never a pass): give the being the right goal
s3_b 9104, A2 moving, A2-1's seeds, 6,000 beats. For bodies whose food is low and below .7, the going goal (Mind.plan_goal, B1's path) is the
going unit of the TRUE food corner; walked by the being's own map and skill. Arm 1: weighed by its earned record (as B1); arm 2: full weight.
Readings: deaths and wait fall to near the walkers' (wait ~67) -> the being can get there once it has the right goal: the gap is the goal
(belief), and a belief that is right ~.75 needs "empty -> look elsewhere" (v12.1's failed-attempt evidence) to become right enough; they do
not fall -> its walking toward a goal is the gap (map, skill or how the lean competes in choice) - the belief-to-action interface itself.

## D44 result (full-weight arm): the right goal does not help - walking to a goal is the wall
s3_b 9104, A2 moving, the true food corner as the going goal at full weight: deaths 126 (A2-1 91), food wait median 280 (251), died hungry
108. Reading as registered: they do not fall -> the being's walking toward a goal (its own map, its skill, or how the lean fares in choice)
is the gap, not the belief. Rerun (same arm, and the earned arm) with two more readings: per beat, bodies holding the goal moving closer /
same / farther on the true map; and how far the going unit chosen for the corner really sits from it (cells).

## D44 rerun (approach read-out): the map is right, the steering is weak
| arm | deaths (A2-1 91) | wait (251) | steps closer / farther / same cell | goal unit from the corner |
|---|---|---|---|---|
| full weight | 126 | 280 | 20,959 / 13,657 / 131,162 | 0.40 cells |
| earned (ended at .1) | 79 | 290 | 21,418 / 14,701 / 124,296 | 0.39 cells |
The going unit for the corner sits 0.4 cells from it (the map holds the corner). Of the steps that change cell, 60% go closer and 40%
farther (a walker on the true map: nearly all closer). Reading: the being's own walking skill turns it toward a known place only weakly.
Gate 1 narrowed: knowing where (V1 .74, v12.1) is partly in hand; arriving there is not.

# D45 (registered before running): the walking skill learns four times as often
Going.skill (goal-conditioned, trained on lived pieces) learns every 250 beats instead of 1,000 (same updates per call); nothing else.
Setting as D44's earned arm (true goal, earned weight; s3_b 9104, A2 moving, A2-1's seeds) - the steering read-out is direct there.
Bars: closer share of cell-changing steps >= .75 (now .59) and deaths below A2-1 (91). Readings: met -> the skill was under-trained for
places it seldom lived; then the same without the judge's goal (the being's own V1-style belief); not met -> learning more is not enough:
the founder's decision on an innate homing vector read from path integration (vector navigation, as insects and mammals).

## D45 result: not met - learning the skill four times as often does not sharpen the steering (and costs lives)
Closer share of cell-changing steps .575 (D44 earned .593); deaths 174 (D44 earned 79, A2-1 91); wait 292. Reading as registered: learning
more is not enough. The being's goal-conditioned walking skill, trained on its own lived pieces, does not become a reliable way to a known place
- more updates on the same lived pieces made it worse, not better. The next step is the founder's decision: an innate homing vector read from
path integration (the direction to a remembered place computed from where the path organ says the body is and where it was at that place -
vector navigation, as insects and mammals). Gate 1 budget: 7 of 10 used.

# Draft, NOT registered (awaiting the founder's decision): an innate homing vector from path integration
What exists: the path organ (body_contract.PathOrgan, innate since 2026-11-24, founder-approved) integrates the body's own felt motion into
a position p and heading h (birth frame) and offers multi-scale phase codes of p to the mind. The going organ remembers places as codes.
What it would add (one innate organ, no want, no rule about when to go): for any remembered place (a going unit), the position the path organ
held when the body was there (kept per unit as a running mean of p, the body's own integrated position - not the judge's); the homing vector
to it = that position minus the current p, turned into the body's frame by -h; offered to the walking skill as its goal input (instead of, or
beside, the goal's code). Animals: desert ant and rodent vector navigation (Wehner; Etienne & Jeffery 2004; grid-cell vector models, Bush,
Barry, Manson & Burgess 2015). Whether to walk there stays the being's (the lack, the value, the going lean); the vector only says which way.
Limits: drift of path integration over long trips (reset at birth only; landmarks do not correct it yet); walls - a straight vector points
through them, so it guides inside open space and the map's chain of units still has to route around walls (the vector to the NEXT unit on the
chain, not to the far goal).
First check if approved (D46, judge's true goal as in D44, earned arm): closer share of cell-changing steps >= .75 (now .59) and deaths below
A2-1's 91; then without the judge's goal. Budget: gate 1 has 3 of 10 left.

# D46 (registered before running; founder 2026-11-26 "Yes, register it"): an innate homing vector from path integration
Built as drafted (atanor_os/emerge/going.py, Going.homing, default off): each place unit keeps the mean position the path organ held there (the
body's own integrated position); toward a goal, the vector to the NEXT unit on its own chain of lived crossings, in the body's frame; each
gesture scored by the body's own forecaster's foreseen felt motion (un-normalised by its own sense statistics): progress along the vector +
heading alignment after the turn (equal weight, each standardised). No gesture is named; whether to go stays with lack, value and choice.
Setting as D44 (s3_b 9104, A2 moving, A2-1's seeds, the true food corner as goal for food-low bodies), two arms: full weight, earned weight.
Bars: closer share of cell-changing steps >= .75 (D44 .59 / .59) and deaths below A2-1's 91, in the earned arm. Readings: met -> the being can
now walk to a known place; next the same without the judge's goal (its own belief: V1b's relief memory or v12.1), which is gate 1 itself;
closer share up but deaths not down -> arriving is no longer the wall; the bodies die of something else (what they do on arrival, water).
Smoke (full weight, 800 beats): closer share .71, deaths 0.

## D46 result: with the right goal, the homing vector lets the being arrive and live - when it is heard
| arm (9104, true goal) | deaths (A2-1 91) | food wait (251) | died hungry | closer share | weight |
|---|---|---|---|---|---|
| full weight | 5 | 131.5 | 3 | .692 | 1.0 |
| earned weight | 126 | 292 | 114 | .570 | .10 (floor) |
Bars (set on the earned arm): not met (.57; 126). But the full-weight arm, the same organ heard at the going lean's own weight: deaths 91 -> 5,
wait 251 -> 132 - the first time the being reaches a known place reliably enough to live in A2. The earned arm failed because the earned
record (correlation of push with wholeness change over the next 60 beats) cannot credit a trip whose payoff comes only on arrival; it floored.
The main line's own going lean is not weighed by that record (it enters at W = 1), so the consistent step is to make the homing vector the
going organ's own way of walking, at its own weight, toward where its own memory believes the relief is.

# D47 (registered before running; gate 1 itself - no judge's help): the being's own memory + the homing vector
The going organ's own lean (its chain toward the unit its relief memory values most for the lacking channel, hops ahead) walked by the homing
vector (Going.homing) instead of the skill; relief memory fading .99 (V1b: belief of the food corner .73), map .9995. No oracle goal, no plan_goal.
Runs: s3_b 9104 and s3_a 9101, A2 moving and still, A2-1's seeds, 6,000 beats (4 runs, two at a time).
Gate 1 bars (moving, vs A2-1 moving): food wait median <= .75x (<= 188 / <= 68) and deaths at most half (<= 45 / <= 3); still: deaths not above
A2-1 still + 3 and wait not above 1.25x. Readings: met in both rooms -> gate 1 passed on our side (then seeds and MineLand); met in one ->
partial, a second start; not met -> what is left is the belief (v12.1 next) or the cost of a fast memory away from food (V1b).
Gate 1 budget: this is 9 of 10.

## D47 result: not met - wired into the going's own chain, the homing vector kills (my wiring, not the vector)
| run | deaths (A2-1) | food wait (A2-1) | believed food corner |
|---|---|---|---|
| 9104 moving | 314 (91) | 419 (251) | .32 |
| 9104 still | 228 (1) | 74 (70) | .64 |
| 9101 moving | 136 (6) | 359 (91) | .34 |
| 9101 still | 0 (0) | 62 (46) | 1.0 |
Reading: worse everywhere, even in a still world (9104). D46 walked a breadth-first path to one chosen goal unit (deaths 91 -> 5); D47 hooked
the vector into the going's own chain (the highest-valued neighbour, hop by hop), whose values under a fast-fading relief memory are near
zero and tied - the chain points almost anywhere, and the vector walks the body there firmly (the skill had been soft enough to forgive it).
The D47 hook is switched off (Going.homing_lean). Gate 1 budget: 9 of 10.

# D48 (registered before running; the last gate-1 run): D46's way with the being's own belief as the goal
Goal (no judge): for a body whose lowest store lacks > .3, the going place unit with the highest relief value for that channel (its own
relief memory, fading .99 as V1b); reached by the breadth-first path over its own lived crossings and the homing vector (D46's path), at full
weight (the going lean's own weight). s3_b 9104 and s3_a 9101, A2 moving and still, A2-1's seeds, 6,000 beats.
Gate 1 bars as D47. Readings: met in both rooms -> gate 1 passed (then seeds, MineLand); not met -> gate 1 is not passed within its budget on
our side: the stop signal is reached for our route, and with Astra's v12.x still below .8 on a real body, the roadmap's rule puts plan B
(atanor_os/PLAN_B_WORLD_MODEL_CHOOSER.md) to the founder.

## D48 result: gate 1 met in 9104, missed narrowly in 9101 - the first time the being keeps up with a moving world by itself
Own belief (relief memory .99) as the goal, breadth-first path over its own lived crossings, homing vector; no judge's help. A2-1 in brackets.
| run | deaths | food wait median | died hungry | believed food corner | gate 1 bar |
|---|---|---|---|---|---|
| 9104 moving | 12 (91) | 154 (251) | 12 | .725 | deaths <= 45, wait <= 188 - met |
| 9104 still | 0 (1) | 53 (70) | 0 | 1.0 | <= 4, <= 88 - met |
| 9101 moving | 9 (6) | 69 (91) | 8 | .708 | deaths <= 3 - not met; wait <= 68 - not met by one beat |
| 9101 still | 0 (0) | 36 (46) | 0 | 1.0 | met |
Reading: in 9104, where the moving food cost most, deaths fall 91 -> 12 and the wait 251 -> 154; still worlds get better, not worse, in both
rooms (wait 70 -> 53, 46 -> 36). In 9101 the wait falls 24% (bar 25%) and deaths are 9 vs 6 (small counts, one start). As registered for the
gate (D47's readings): met in one room -> partial, a second start. The budget of ten is used; whether the second start runs (the eleventh) or
the stop signal is read is the founder's call. This is the strongest result on the line: knowing where (its own fast relief memory) + an
innate homing vector + a path over its own map lets the being keep up with a changing world without any help.

# D48 second start (registered before running; the 11th gate-1 run, one past the budget - run because D47/D48's registered reading
"met in one room -> partial, a second start" calls for it)
Same as D48 with new seeds (+1000), both rooms, moving and still. Control for the moving arms: A2-1's moving arm at the same new seeds
(the current being without homing/own-goal), run alongside, so the bars compare like with like. Gate 1 read over the two starts summed:
moving - wait median (pooled) <= .75x control's and deaths <= half of control's, in both rooms; still - deaths <= control + 3, wait <= 1.25x.

## Gate 1 over two starts: met in 9104, not met in 9101 - the capability is there, the bar in the easy room is not reached
Homing + own goal (D48) vs the current being at the same seeds (start 1: A2-1; start 2: same-seed control):
| room | deaths, two starts summed | wait median (mean of two starts) | ratio | gate 1 bar | still world (deaths; wait ratio) |
|---|---|---|---|---|---|
| 9104 moving | 39 (12 + 27) vs 144 (91 + 53): -73% | 181 vs 266 | .68 | met (<= half, <= .75) | 0 vs 1; .74 - no harm, better |
| 9101 moving | 16 (9 + 7) vs 15 (6 + 9): +7% | 78 vs 100 | .78 | not met | 0 vs 0; .83 - no harm, better |
Reading as registered: gate 1 needs both rooms; it is met in one. In the room where moving food was costly (9104) the being now keeps up:
deaths fall by three quarters and the wait by a third, on both starts. In 9101, where the current being already lives well with moving food
(about 7 deaths per 6,000 beats), the wait falls 22% (bar 25%) and deaths do not fall (16 vs 15 - counts near the floor). And in still worlds
the new way is better, not worse, in both rooms.
My error in the bar: "deaths at most half" in a room whose baseline has ~7 deaths cannot be read (one or two deaths decide it); the wait bar
was the meaningful one there and it was missed by 3 points. Gate 1 budget: 11 used (one past ten).
For the founder: (a) read gate 1 as passed in substance (adopt homing + own goal into the main line; check MineLand; go on to gate 2 with
bars that avoid floor counts), or (b) hold to the letter (not passed in both rooms) and take the stop signal to plan B. My recommendation is
(a); the letter is (b).

# Founder's reading of gate 1 (2026-11-26): passed in substance
The founder read gate 1 as passed in substance: the capability is there (9104: deaths -73%, wait .68x over two starts; still worlds better in
both rooms), and the miss in 9101 sits on a bar near its floor. The bar as written was not met in 9101; that stays on the record.
Adopted into the main line (atanor_os/emerge/going.py Going.innate / Going.own_goal; mind.py uses its own goal at full weight from beat 50):
the innate homing vector (D46) + seeking its own believed relief (D48) + relief memory fading .99 (V1b). Switched on in the room builder
(tools/s4_kin.being) and in MineLand's going organ (tools/ml_live.py --going 1); ATANOR_INNATE_HOMING=0 reproduces every run before this.
ml_live: a recovery now keeps the body's own path organ (its integrated place) as it keeps the going organ, so the homing frame survives.
Check before use (registered): the main-line default in a2_moving_food with no flags reproduces D48 9104 moving (deaths 12, wait 154).

# Gate 2, run 1 (registered before running): A3 with the springs in the far corners, out of view, with the adopted main line
Gate 2 (EMERGE_PLAN, budget 5 registered runs): places out of view and journeys. A3-0's layout (each spring in a far room corner, not seen
from the corridor), s3_a (water left) and s3_b (water right), seed 9301, 6,000 beats, tools/a3_rooms.py, main line as adopted. Control:
A3-0 (same layout, seed and beings, before adoption): ~128 deaths per quarter, the far side almost never reached (water 11 / 6 fills).
Bars (as A3-2's, which were reachable in shape): second-half deaths <= 32 per quarter, and fills of each kind >= 200, in both runs.
Readings: met -> homing + own goal carry the being through journeys out of view; gate 2's next step is MineLand's cake return.
Not met but deaths fall quarter by quarter (as A3-2) -> the far place is learned slowly: the next run is A3-2 (springs in view) with the
main line, to see whether out of view or the journey is what remains. Not met and flat -> its own memory never gets the far relief, so own
goal has nothing to seek (finding first, as G1 in MineLand): report, and the next structure is finding (curiosity toward unknown places,
E1-style second bedrock), not a variant.
Port check (founder 2026-11-26: room principle to MineLand at once): G1's arm A again (wear mineland25/s5000, --going 1, 5,000 steps,
--home -10) with the main line; compared with G1 A (deaths 66, fills 82, cake reach 0 in all windows) and G1 B (85, 124). Reading: deaths
not above G1 A + 25% -> no harm in carry-over; cake reach > 0 in any window -> something new to remember there.

## Check before use: met - the main-line default reproduces D48 exactly
a2_moving_food, 9104 moving, no flags: deaths 12, wait median 154, died hungry 12, believed corner .725, fills [2775, 1852] - identical to D48.

## Gate 2 run 1 result: not met, flat - its own goal holds firmly to places that do not hold relief in the new layout
A3 (springs in far corners, out of view), seed 9301, 6,000 beats, main line (A3-0 before adoption in brackets):
| run | deaths per quarter | need fills per quarter | water / food fills (median wait) | lacking beats in the spurs |
|---|---|---|---|---|
| s3_a water left | 128, 128, 128, 128 (128, 127, 127, 128) | 0, 0, 0, 0 (0, 1, 3, 1) | 0 / 243 (289) (11 / 489 (139)) | .47 (.21) |
| s3_b water right | 128, 128, 128, 128 (128 x 4) | 0, 0, 0, 0 (0, 0, 1, 0) | 302 (106) / 0 (6 / 587 (130)) | .37 (.12) |
Goal changes while held (judge count, Mind.goal_switch / goal_held): s3_a 576 / 356,672 (.16%), s3_b 429 / 356,672 (.12%).
Reading as registered: not met and flat. The far side is never reached (0 fills of the far kind in both), and the near kind is reached LESS
than before (243 vs 489, 302 vs 587 fills) while lacking bodies spend twice the share of their time in the spurs. Its own goal is the place
its relief memory values most, carried from the T room; in the new layout that place (by its own integrated position) is a spur, and the
goal almost never changes (.1-.2% of held beats). So: D47's lesson again, now with its own belief - a firm, skilled walk to a place that no
longer gives. Two things are missing, and they are the same thing seen twice: (1) finding (nothing leads it to where it has never found
relief - G1 in MineLand); (2) giving up a goal when going there brings nothing (the goal is held, not revised; v12.1's failed-attempt
evidence and the founder's / Copilot's "think again only when expectation fails"). As registered, the next is a structure, not a variant.
Gate 2 budget: 1 of 5 used.

# View check (registered before running; judge side only, founder 2026-11-26: "is the viewpoint too high? it sees food from afar and loses
it up close"). Code reading first: the eye sits at half wall height; food is a full-height block (not a floor object), so height cannot hide
it; the picture is 80 degrees wide and a turn is 24 degrees. Record (a2_moving_food --view 1, 9104 moving, main line, A2-1's seeds): share of
beats the food block is in any column of the picture by distance (<1.5, 1.5-3, 3-6, >6 cells), and hungry visits within 2 cells that end
by eating vs by leaving (past 3 cells) or dying, with the share of in-zone beats the food was in view. Readings: in view near (<1.5) far below
far (>6) AND most near misses (>= 60%) had food in view under half the time -> the narrow view is a world-side problem: put a wider view to
the founder; else the near misses are the being's (it sees and still leaves), not the eye's.

# Gate 2 run 1 explained (registered before running; judge side only, explains a built result, does not count against the budget)
a3_rooms --why 1, s3_a water left, seed 9301, 3,000 beats, same main line. Per beat for bodies holding an own goal: share at the goal unit,
share bumping a wall (vs bodies without a goal); for the most-held goal units: where the unit really is (judge's running mean of body
positions there), whether in a spur, its own relief rate (R / visits) and value V per channel. Readings: goals mostly at units whose relief
rate is ~0 but whose V is high -> the goal reads V (discounted value of where it leads) where it should read where relief came: the goal's
source is wrong, and a goal from the relief rate is the one change to try. Goals at units with real relief, bodies seldom there and bumping
more than free bodies -> the homing vector points into walls in a new layout (its own positions carried from the T room); the walk is wrong.
Goals at relief units, bodies reach them -> the memory is right and the world gives nothing there (springs moved): giving up on arrival
without relief, and finding, are what is missing.

## View check result: not met - the eye loses nothing near food; near misses are the being's
9104 moving, main line (deaths 12, wait 154: the same run as D48). Food block in the picture by distance: < 1.5 cells .73, 1.5-3 .40,
3-6 .25, > 6 .09 - near is the MOST visible, not the least. Hungry visits within 2 cells: 574 end by eating, 86 by leaving or dying (13%);
of the 86, the food was in view under half the in-zone beats in 49 (57%, bar 60%); when it ate, food was in view .77 of the in-zone beats.
Reading as registered: the narrow view is not a world-side problem (the first condition fails outright). The founder's sighting ("sees food
from afar, loses it up close, comes back") is real but rare (86 of 660 near visits) and is about half turning away, half leaving with food
in sight. Side finding from the founder's viewer (one body): relief memory fading .99 a beat suits 64 bodies pooling their reliefs; one
body eats about every 400 beats, so its memory of where food was is nearly gone (half-life ~70 beats) when it is hungry again. To register:
a one-body check (fading by beats vs by its own experience).

# D46b (registered before running; founder 2026-11-26 on the viewer: "it knows where to go but cannot move its body skilfully")
The viewer shows hexagon loops around the food corner: 0.4 cell forward + 24 degrees a beat traces a polygon ~2 cells across. Cause in my
D46 formula: a gesture scores by progress ALONG the homing vector (projection), so overshooting still scores, and forward+turn beats turning
in place even inside the turning circle. Change (one): the progress part becomes minus the distance left after the gesture, by its own
foreseen felt motion (an overshoot counts against it); alignment part unchanged. Not a behaviour rule: the same forecaster, the right measure
of "closer". Run: A2 9104 moving, main line + D46b (--home-rem 1 --view 1), A2-1's seeds, 6,000 beats; control = the view-check run (main
line, same seeds: deaths 12, wait 154). Also recorded: beats spent within 2 cells while hungry before eating (docking). Bars: docking beats
median down by >= 25% and food wait not worse (<= 154 x 1.1), deaths not above 12 + 5. Met -> adopt into the main line; then the same in 9101
and A3 (the walk out of view). Not met -> the loops are not the formula's; next is the body's motor range (graded speed and turn).

## Gate 2 run 1 explained: most goals are place units it has never been to in this world, walked to its own birth point - my bug
s3_a, 3,000 beats (judge side). Held-goal beats 177,024; at the goal unit 259 (.15%). Most-held goal units:
| unit | share of held goals | judge-seen in A3 | its own homing position | relief rate (water, food) | V |
|---|---|---|---|---|---|
| 39 | .71 | 0 (never there) | (0, 0) = never set = its own birth point | 0, 0 | 0, .006 |
| 36 | .16 | 492, in a spur | (2.4, 4.0) | 0, 0 | 0, .009 |
| 40 | .13 | 0 | (0, 0) | 0, 0 | 0, .010 |
(Wall bumps read 0 for every body - the bump reading is not informative here and is not used.)
Reading: none of the three registered explanations exactly; nearest is the first (the goal's source is wrong), and the cause is a bug in my
own goal (Going.own_goal): (1) it takes the argmax of V even when every value is ~0 - after the relief memory fades (.99 a beat) and with
no far relief ever found, the "goal" is the top of noise; (2) units never visited in this layout have no homing position (Pu stays at its
zero start), which is the body's own birth point - so the homing vector walks it back toward where it was born, and it never reaches
the unit, so the goal never changes. In A2 every unit was visited, so this did not show. Fix (a correction, not a gate-2 run): a goal only
where its own memory holds relief for that channel (relief rate > 0) and only at a unit whose place it has been (homing position set);
otherwise no goal (its ordinary choice). Check: A2 9104 unchanged within noise (deaths <= 17, wait <= 170). Expected in A3: back to about
A3-0 (no harm, no gain) - the far spring still has to be found first. Then gate 2 run 2 is the finding structure.
Order amended before any D46b data (the own-goal fix landed in the code first): (1) the fix check (main line + fix, --view 1) is run and
read against the view-check run; (2) D46b's control becomes that fix-check run (same code but --home-rem), so D46b still changes one thing.
D46b reading amended before its data (founder 2026-11-26, "명심해"): distance and direction must be content offered to choice, never the
decider; "least distance left" choosing the gesture is a hidden objective function. D46b is therefore a diagnostic only (does the loop come
from the measure of closeness?) and is not adopted into the main line whatever it shows. Said plainly about what is already adopted: D48's
own goal enters choice at full weight (not weighed by its own record), so in practice the walker decides once a goal is set - the same
borderline. The principled form, to design next: the homing organ offers, per gesture, what its own forecaster says that gesture does to the
way left (content); how much that counts is learned from its own wholeness change (the one allowed value), as the other parts of the score.

## Fix check: not met - the fix costs A2 (deaths 19 vs 12, wait 212 vs 154; bars <= 17, <= 170)
Requiring a relief rate > 1e-4 also drops faint memories: with relief fading .99 a beat, where food was an hour of beats ago is faint but
still points the right way (its relative values carry it), and in A2 that faint pointer helped. So the faint values in A3 were faint
memory from the T room, not noise; the real bug is only (2): units never visited in this layout have no homing position (zero start =
birth point). Fix 2 (one amendment, before any further run): keep only the homing-position condition (Pn > 0); no relief threshold.
Check as before (A2 9104: deaths <= 17, wait <= 170), then A3 s3_a 3,000 beats --why to see where its goals go.

## D46b result (diagnostic only, not adopted): the loops come largely from my measure of closeness
Against the fix-check run (same code but the measure): docking beats (hungry, within 2 cells, until eating) median 10 -> 6 (-40%, bar
-25%), mean 17.8 -> 12.7; food wait 212 -> 180; deaths 19 -> 8. So "progress along the vector" makes the body circle near the goal; a
measure that counts overshoot docks faster. As the founder ruled, this stays a diagnostic: the main-line form must offer this as content
(per gesture, what its forecaster says the gesture does to the way left) and let choice learn how much it counts.

## Fix 2 check: not met, and the same numbers as fix 1 (A2 9104: deaths 19, wait 212, docking 10) - my reading of fix 1 was wrong
The relief threshold changed nothing in A2; what costs A2 is the homing-position condition itself. In A3 (s3_a, 3,000 beats) fix 2 sends
goals to units it has been to (36, 38: in the spurs, .75 / .25), bodies are at the goal 12.6% of held beats (was .15%), food fills 26 (11),
deaths the same (64 a quarter), water never found. Implication to check before anything else: in 9104 the birth point (path-organ zero) is
the stem's top, the hub of the T room, equally near all three food corners. So D48's walk "to a never-visited unit" was a walk to the hub
- a return-to-nest move that nobody registered, and it may be part of gate 1's result.
# Check (registered before running; judge side): how much of D48's A2 result came from goals at units with no homing position
A2 9104 moving, ATANOR_GOAL_FIX=0 (D48 as it ran; must reproduce deaths 12, wait 154), counting the share of goal-beats at units with no
homing position. Reading: share >= 25% -> gate 1's result rests in part on an unregistered return-to-birth-point move; say so in the gate-1
record, and treat "return to nest when the goal is unknown" (path integration's home vector, as desert ants) as a candidate innate trait to
put to the founder, not as found by the being. Share < 25% -> the fix's cost has another cause; look before changing anything.

## Speed (founder 2026-11-26, roadmap step 1): the path search copies the map to the host once and searches once per starting unit
Profiled (400 beats): choice 19.6 s -> 7.2 s; the search was 40% of a beat (per-body GPU reads and writes). Equivalence over a full run:
A2 9104 moving, 6,000 beats, every number identical to the run before the change (deaths, fills, waits, view check); 456 s -> 394 s with
other runs sharing the GPU. Next costs: the world's step (12 sub-steps a beat, 6.5 s / 400 beats) and learning in after() (5 s).

## D48 birth-point check: < 25% - the result does not rest on it; and my "bug" reading was mostly wrong
ATANOR_GOAL_FIX=0 reproduces D48 exactly (deaths 12, wait 154). Goal-beats at a unit with no homing position: 6,459 of 161,334 (4.0%);
goal changes 1,026. Reading as registered: the fix's cost has another cause. Looking (code, no run): the homing vector aims at the unit
`hops` (4) ahead on the breadth-first path over its own lived crossings, not at the goal itself; the goal's own position matters only in
the last hops. So a never-visited goal is still walked toward correctly through units it knows - "walks to its birth point" happens only
near the end of such a way, rarely. Excluding those goals (fix 1 / fix 2) throws away correct goals (where it remembers food from its
earlier life, not yet visited in this one) and costs A2 (12 -> 19 deaths, 154 -> 212 wait). In A3 the goals were the T room's remembered
places, walked along T-room crossings - the old map, not a bug. Decision: the main line goes back to D48's goal (ATANOR_GOAL_FIX default
0) once LW1's arms (all run with fix 2, so they compare among themselves) are done. Gate 1 stands as recorded.

# W1 wall pattern (registered before building; founder 2026-11-27, a quick world check: "walls look all alike - put patterned wallpaper?")
Now: each wall face has one colour, tinted by which way it faces (the 2026-11-24 far cues, N/E/S/W) and shaded by distance - so two places
facing the same way look nearly the same, and moving along a wall shows no flow. Motion itself is known from the body (felt motion -> path
organ); the question is whether the EYE can tell places apart and follow motion. Change (world, one): RoomBody.pattern - every wall cell
face carries vertical stripes whose spacing and phase come from a fixed hash of the cell and face (a fixed property of the world, like
real wallpaper; nothing about food or water). The being's eye is unchanged (its encoder never saw stripes).
Run: A2 9104 moving, main line, A2-1's seeds, 6,000 beats, with and without pattern (judge records identical). Judge-side probe: ridge
regression from the being's own eye code (Organs.z) to the judge's (x, y), fitted on beats 0-3,000, tested on 3,000-6,000.
Bars: probe error falls >= 25% with pattern, and the being is not worse (deaths <= control + 5, wait <= 1.1x control). Readings: both ->
put patterned walls to the founder as the room's default; probe better but behaviour worse -> the eye needs to grow into it first (pattern
during growth, a later step); probe not better -> the eye code does not carry place even when the world does (an eye question).
Runs after LW1 (one GPU run at a time).

## Correction (2026-11-27): the view check measured the wrong picture - the founder was right; the being cannot see food when it can eat
The view check counted food in the ray-cast columns (room3d_gpu.picture's geometry: eye at half a 1-cell wall, springs full height). The
being's own eye is RoomBody.render: eye 1.6 cells high, walls 2.0, springs 1.0 high, horizon at row 102 of 160 (58 rows below it). A
spring's top is below eye level, so near it the spring falls under the bottom of the picture. Rendered (body facing the food block's face
in the leg): food pixels at distance .6 / .9 / 1.2 / 1.5 / 2.0 cells = 0 / 0 / 0 / 96 / 1,072 at eye 1.6, and 8,142 / 6,692 / 5,612 /
4,662 / 3,672 at eye 1.1. Reach is 1.2 cells: at eye 1.6 the food is out of sight exactly when it can be eaten - the "sees it from afar,
loses it up close, comes back" the founder saw, and a world-side cause of the docking loops. My answer that the eye was fine was wrong
(I read the wrong renderer). The founder decided on 2026-11-24 to lower the eye (1.1) "from the next world, if it checks out"; it was
never applied. The viewer had the same error (it drew the columns' picture); it now draws the being's own picture with its fovea and rings.

# E-height (registered before running; founder 2026-11-27 "Yes, go to 1.1", applying his 2026-11-24 decision)
The room's eye height goes from 1.6 to 1.1 cells (RoomBody.default_eye), so a spring stays in the picture up to touching it. The being's
eye grew at 1.6; nothing else changes. Run after LW1: A2 9104 moving, main line with D48's goal (ATANOR_GOAL_FIX default back to 0 first),
A2-1's seeds, 6,000 beats, --eye 1.1 --view 1. Control: the D48 reproduction (goalfix0_9104: deaths 12, wait 154, docking beats median
in its record). Bars: docking beats median down >= 25%, deaths <= 17, wait <= 170. Readings: met -> 1.1 becomes the room's default
(all later room runs; earlier runs keep 1.6 in their records); docking not better -> the loops are the walk's (D46b), not the eye's;
worse elsewhere -> its eye needs to grow at the new height (a growth stage), reported before any default change. 9101 follows if met.

## E-height result: not met as registered (docking -17%, bar -25%); deaths and wait better
A2 9104 moving, eye 1.1 vs the D48 reproduction (eye 1.6): deaths 7 vs 12, wait 161 vs 154 (bar <= 170), docking beats median 5 vs 6
(mean 10.9 vs 12.6), near visits ending in eating 571 / leaving 114 (574 / 86). Reading as registered: docking not better by the bar ->
the loops are mostly the walk's (D46b), not the eye's; 1.1 is not made the default on this run. (The eye grew at 1.6; one start.)

# Anticipation check (registered before running; founder 2026-11-27 saw it wait in a corner before food came; Copilot: log, don't read
screenshots). Judge side: in the last 100 beats of each food period, body-beats within 1.6 cells of each corner. Each corner is compared
with itself: its count when it is the NEXT corner vs when it is the OTHER one (neither current nor next) - this removes "it likes that
corner anyway" (e.g. top-left is on the way to water). Run: the D48 setting (main line), A2 9104, A2-1's seeds, 6,000 beats, after LW1b.
Reading: next > other by >= 1.5x for at least two of three corners -> an early expectation of where food goes next (never seen before on
this line: A2-0/A2-1 found none); else -> staying at good places and food arriving (Copilot's hypothesis A).

# World bug (found by the founder on the viewer, 2026-11-27): food moved onto a body traps it inside the block
A2's put() turns the new corner's cell into food for every body, wherever the body stands. A body in that cell is then inside a block,
and the world lets a body move only into floor cells - so it cannot leave until food moves again (300 beats). It can eat (the reach ray
starts inside food) but cannot reach water: seen on the viewer with food .99, water .07. Present in every A2 run (A2-0 on, D44-D48, LW1,
E-height); both arms of each comparison had it, but a being that waits in corners (homing + own goal) is trapped more often.
Count added (judge side): body-beats inside a block, and deaths inside. Smoke: 20 body-beats in the first 320 beats (one move).
Plan (registered): the anticipation run (D48 setting) records it. If deaths inside >= 5% of deaths or trapped body-beats >= 1% of all,
the world is fixed (a body may step out of the cell it stands in, whatever that cell has become - the least change; nothing else) and
gate 1's pair (A2-1's moving arm and D48, 9104 and 9101) is rerun in the fixed world before anything else builds on A2.

## Anticipation check: not met - it lingers where food WAS, it does not wait where food WILL be
D48 setting, 9104, 6,000 beats (reproduces D48: deaths 12, wait 154). Body-beats near each corner in the last 100 beats of a period,
each corner compared with itself (next vs other = the corner food just left):
corner 0 (leg end): 127 vs 61 (2.1x); corner 1 (top-left): 705 vs 1,420 (.50x); corner 2 (top-right): 91 vs 219 (.41x).
Reading as registered: one of three >= 1.5x -> no expectation of the next place. Two corners show the opposite: bodies stay more at the
corner food has just left (its relief memory lags the world), as A2-1 found. The founder's "waits in the corner" scenes are lingering at a
remembered place and, in part, being trapped (below). Copilot's hypothesis A stands.

## World bug size: over the bar -> world fixed
Same run: trapped body-beats 7,200 of 384,000 (1.9%; bar 1%); deaths inside 0 (deaths 12). Fix (one change): a body standing in a cell
that became a block may move within it and step out (atanor_os/emerge/room_body.py RoomBody.step, under ATANOR_WORLD_FIX=1; my first try
put it in room3d_gpu.World.step, which the room body does not use - caught by a smoke check). Smoke, 700 beats: trapped body-beats 300 -> 2.
# Gate 1 in the fixed world (registered before running): A2-1's moving arm (ATANOR_INNATE_HOMING=0) and D48 (main line), 9104 and 9101,
A2-1's seeds, 6,000 beats, ATANOR_WORLD_FIX=1. Bars as gate 1's (deaths <= half of the control, wait <= .75x the control) read per room.
Reading: met as before (9104) -> gate 1's result is not the bug's; the fixed world becomes the default (ATANOR_WORLD_FIX default 1) and
later A2 work uses it. Changed -> report the size before anything builds on A2. Runs after LW2 (LW2 compares with controls in the old world).

## Gate 1 in the fixed world: the effect shrinks - the bug hurt the control more than the homing being
A2, A2-1's seeds, 6,000 beats, ATANOR_WORLD_FIX=1 (old world in brackets):
| room | A2-1 control deaths / wait | D48 deaths / wait | deaths change | wait ratio | gate 1 bars (<= half, <= .75x) |
|---|---|---|---|---|---|
| 9104 | 46 / 247 (91 / 251) | 25 / 174 (12 / 154) | -46% (was -87%) | .70 (.61) | deaths not met (25 vs <= 23), wait met |
| 9101 | 5 / 93.5 (6 / 91) | 11 / 82 (9 / 69) | +6 bodies (small counts) | .88 (.76) | not met |
Bodies still in a block for a while: 92-449 body-beats (they can leave now; standing in the food cell they can eat from inside); none die
there. Reading as registered ("changed -> report the size before anything builds on A2"): in the true world the innate homing + own goal
still shortens the hungry wait in both rooms (.70x, .88x) and roughly halves deaths where the moving food was costly (9104), but the
"deaths -73% over two starts" figure was inflated by the bug, which trapped the control's bodies more (91 -> 46 deaths when fixed). Gate
1 by its letter is not met in the fixed world in either room. Said plainly to the founder: the capability is real but about half the
size first reported. Decision taken while the founder sleeps (he asked me to carry on): the fixed world is the true world, so every A2
run registered from now uses ATANOR_WORLD_FIX=1; LW3's runs already queued stay in the old world only because their controls are there.

# G2a (registered before running; diagnostic, does not count against gate 2's budget): can unfamiliarity reach the far side at all?
Theory first: gate 2 run 1 never reached the far kind (0 fills); LW3 in A3 (s3_a, 3,000 beats) distrusts the old map (trust .02-.15) and
deaths fall 64 -> 52 in the last quarter, but nothing leads it to where it has never found relief. Before building a learned trust for an
unfamiliarity content, check cheaply whether such content, at a fixed designer weight, gets bodies to the far spring at all.
Runs: a3_rooms, s3_a (water left), seed 9301, 3,000 beats, true world, main line (learned trust in homing) - arm M; the same + E1b's
unfamiliarity in the score at weight 1 (--roam 1) - arm U. One start each (diagnostic: the answer sought is 0 vs not 0).
Readings: U's far-kind (water) fills > 0 and M's ~0 -> the content can carry bodies there; next = its trust learned in the LW3 frame
(promise kept = a relief event after following it), registered as gate 2 run 2 with >= 3 starts. Both ~0 -> unfamiliarity of the
foreseen state does not reach through the doorway in 4 beats of foresight: report; the next is the reach of the content (longer
foresight or the place organ's thin units as content), not a weight. U far fills > 0 but deaths up by > 25% -> say so; same next step.

## G2a result: the content reaches the far side, but at a fixed weight it trades the near kind away
s3_a, seed 9301, 3,000 beats, true world. (Lacking -> fill events; deaths per quarter.)
| arm | deaths per quarter | far kind (water) fills | near kind (food) fills | homing trust end |
|---|---|---|---|---|
| M main line (learned homing trust) | 64, 64, 64, 52 | 29 | 182 | .15 |
| U main line + unfamiliarity, weight 1 | 64, 64, 64, 63 | 79 | 7 | .42 |
Reading: no registered reading fits exactly. M is not ~0 on the far kind: with the homing trust learned (and falling to .15) the main line
alone already reaches the far spring 29 times (gate 2 run 1, full weight, 6,000 beats: 0) - distrusting the old map frees the bodies.
U reaches it almost three times as often (79), so the content does carry bodies through the doorways - but at weight 1 it drowns the rest
of the score: the near kind falls 182 -> 7, last-quarter deaths 52 -> 63 (+21%, under the 25% line). That is exactly what a learned trust
should settle (how much to follow the unfamiliar, from its own record). So the next is as the first reading: gate 2 run 2.

# Gate 2, run 2 (registered before running): the unfamiliarity's weight learned from its own kept promises (LW3 frame)
One change from G2a's U: Mind.learned_roam = LearnedWeight(mode="reli", prior .5) replaces the fixed weight 1. A promise = a beat on which the
unfamiliarity swung the choice (the gesture done is the unfamiliarity's top one and differs from the top of the rest of the score); kept =
a relief event (wholeness rise beyond its own running mean + 3 sd) within 30 beats; one open promise per body; counts fade x.995 per
closed promise - the same rule as the homing trust, nothing new. Content, never decider; reward only its own wholeness change.
Runs: a3_rooms, s3_a, 6,000 beats, true world, seeds 9301, 9302, 9303; arms M (main line), UF (--roam 1), UL (--roam 1 --roam-trust 1). 9 runs.
Bars, pooled over the three starts: (1) gate 2's own (second-half deaths <= 32 per quarter, fills of each kind >= 200 per start) -
not expected; (2) the frame: UL's total deaths below both M's and UF's, and UL's far-kind fills above M's. Readings: (2) met -> the
learned unfamiliarity trust goes into the main line (finding by its own record); then s3_b and 9104/9101 A2 checks for harm (>= 3 starts).
(2) not met with UL ~ M -> the promise is kept too rarely to earn weight (report its trust path); UL ~ UF -> the trust does not fall where
it should. Gate 2 budget: this is run 2 of 5. The L1 comparison (full homing weight) is gate 2 run 1 (seed 9301: 0 far fills).

## Gate 2 run 2 result: not met - the unfamiliarity's learned trust sinks to ~.06 in every start (the promise rule is unfair to it)
s3_a, 6,000 beats, true world; per start deaths by quarter, far (water) / near (food) lacking->fill events, homing trust end, unfamiliarity trust end:
| seed | M main line | UF unfamiliarity weight 1 | UL unfamiliarity trust learned |
|---|---|---|---|
| 9301 | 128 116 124 128; 181 / 369; .43 | 128 127 99 147; 258 / 65; .24 | 128 128 128 128; 0 / 538; .02; .063 |
| 9302 | 128 113 119 115; 346 / 224; .61 | 128 128 128 128; 298 / 0; .43 | 128 127 120 120; 386 / 105; .66; .057 |
| 9303 | 128 105 100 81; 238 / 446; .59 | 128 127 128 126; 357 / 9; .56 | 128 107 123 112; 354 / 128; .58; .066 |
| pooled | deaths 1385; 765 / 1039 | 1522; 913 / 74 | 1477; 740 / 771 |
Bars: (1) gate 2's own - not met (as expected). (2) UL's deaths below both M and UF (1477 vs 1385 / 1522) and far fills above M's (740 vs
765) - not met. Reading as registered: UL ~ M and its trust is kept too rarely to earn weight. Its path (9301): .5 -> .009 within 600 beats,
then .04-.07 for the rest of the life, in all three starts. Why, by reading the rule (my design flaw, said plainly): the homing promise is
judged at arrival (the moment the content says "here"), the unfamiliarity's at the first step it swings - and most first steps of a journey
give nothing within 30 beats. Judged by the absolute rate of relief within 30 beats, an explorer always loses; ~.06 is likely near the base
rate of a relief within any 30 beats. Side findings: the main line alone reaches the far kind in every start (765 pooled; gate 2 run 1: 0)
and in 9303 its deaths fall quarter by quarter (128 -> 81) - distrusting the old map lets it learn the new room slowly; at weight 1 the
unfamiliarity starves the near kind (74 pooled). Gate 2 budget: 2 of 5 used.
Next (to register after a cheap judge-side check): judge each promise against the base rate - P(relief within 30 | followed) vs
P(relief within 30 | not followed), trust = their contingency (ANCCR, Jeong 2022; .5 = no difference). Check first: the base rate of a
relief within 30 beats on ordinary beats in these lives; if it is ~.05, the reading above holds.

# C1 (registered before running; judge side only, founder 2026-11-27 on the one-body viewer: "circling like a stereotypy - does it fail to
# find because it circles, or circle because it cannot find?")
Circling (judge's definition): over the last 15 beats the body moved > 3 cells yet ends < 1 cell from where it was. Per living beat, circling
vs not: share; decision source (strong pull / value / random / hold / try); own goal held; hungry; for hungry beats the distance to the food
(< 2, 2-5, > 5 cells); gestures done. Runs: a2_moving_food --circ 1, 9104_0, s3_b, one body (the viewer's case) and 64 bodies, main line,
3,000 beats, reps 0-2. (64-body 400-beat smoke: circling 10% of beats; hold decides 73% of circling beats vs 77% otherwise.)
Readings: hungry circling mostly far from food (> 5) with no own goal -> it circles because it has nowhere to go (nothing pulls; the held
gesture turns): the fix is in what pulls, not the walk. Hungry circling mostly near food (< 2) or with a goal held -> it has a place and the
walk fails there (the D46 loop): circling stops finding; the walk's measure of closeness is what to look at, as content (D46b stays a
diagnostic). One gesture class dominating circling beats with hold deciding -> a held curving gesture traces the circle (persistence).
C1 amended before the extra runs: one more judge-side measure - share of goal-holding beats at which the body is in its own goal unit
(its own place code nearest that unit), circling vs not. Reps 0 for one body and 64 bodies, same settings.

## C1 result: it circles with a goal held, far from food and not at its goal unit, by re-choosing a strafe-and-turn gesture
9104, s3_b, 3,000 beats, main line. Circling share of living beats: one body .15 / .18 / .15 (reps 0-2), 64 bodies .12 / .13 / (r2 in file).
One body: goal held while circling .97-1.00 (else .91-.93); hungry .97-1.00; hungry circling > 5 cells from food .67-.88 (else .67-.82);
at its own goal unit while circling .11 (else .08; 64 bodies .05 vs .08). Decision source while circling: hold .73-.75 (else .78-.81),
strong pull .14-.17 (else .10-.12) - not a held gesture; the circling gesture is re-chosen. Gestures: a few dominate circling beats (one
body r2: gesture 80 = forward + turn left, 40% of circling beats vs 6% otherwise; r0: 66 = side-step right + turn right 15%, 48 = side-step
left + turn left 14%, vs 3% each otherwise; the same few in 64 bodies).
Reading against the registered three: not "nowhere to go" (a goal is held almost always), not "orbiting at the goal" (only ~11% at the goal
unit). Nearest is the second: it has a place to go and the walk fails on the way - and the third in a new form: the strong pull (the homing
content) keeps choosing a step-and-turn-the-same-way gesture, which traces a circle. Mechanism suspected from the code (D46's score):
progress (step toward the vector) and alignment (turn toward it) are each standardised and added, so the gesture that does a bit of both
wins every beat; step sideways toward a point while turning toward it = orbiting it. Also possible: its own path-integrated heading drifts
from the true one, so the target always reads as "to the side". The founder's "it knows where to go but cannot move its body" was right.
# C2 (registered before running; judge side only): which of the two - the score's mix, or the heading's drift
During circling vs not: the homing vector's own distance d and angle to the target in the body frame (|th| near 90 degrees steadily ->
the target always reads as to the side); the path organ's heading minus the true heading, its spread over each circling bout vs outside
(drift -> the vector itself is wrong). One body and 64 bodies, rep 0, 3,000 beats.
Readings: heading error spread within circling bouts >= 2x outside -> drift (the path organ, not the score); |th| steady near 90 with small
heading error -> the score's mix orbits a correct target (what to fix is how the homing content is offered: content, with its trust
learned; D46b stays a diagnostic).

## C2 result: no heading drift; the target reads as to the side (|angle| ~90-104 degrees median) whether circling or not
One body: |th| median 104 circling vs 92 otherwise, d 3.7 vs 4.8 cells; 64 bodies: 84 vs 82, 4.7 vs 4.6. Heading error per beat: 0 (the path
organ integrates the true felt turn exactly). Reading: not drift. Neither registered reading cleanly: the target is "to the side" all
the time, not only in circles - the walk seldom lines up with its own vector at all. Turning 30 degrees a beat should line it up in 3
beats, so the suspect is what the homing score believes each gesture does: its own forecaster's foreseen felt motion (prog and algn
both read it).
# C3 (registered before running; judge side only): does its own forecaster foresee the felt motion of each gesture?
For the gesture done: foreseen (forward, side, turn) from the same forecaster the homing score reads vs the felt motion after the step;
correlation per component, turn-sign agreement on turning beats. One body and 64 bodies, rep 0, 3,000 beats. Reading: turn correlation
< .5 or sign agreement < .8 -> the homing score orbits because its forecaster cannot tell which way a gesture turns (fix: the forecaster's
learning of its own motion, not the score); both high -> the score's mix itself (z(prog) + z(algn)) is what orbits.

## C3 result: its forecaster foresees each gesture's motion almost exactly - the circling is the homing score with held gestures
Foreseen vs felt (forward, side, turn) correlation: one body .92 / .94 / .99, 64 bodies .96 / .96 / 1.00; turn sign agreement 1.00 in both.
Reading as registered: the score's mix. Mechanism, from the mind's code: a gesture is re-chosen only on surprise or when its score falls
more than 2 sd below the best (Mind.choose: novel | pre); otherwise it is held (~75% of beats). The homing content scores each gesture by
ONE beat of motion - a step sideways toward the target plus a 30-degree turn toward it is the best single beat when the target is to the
side - and that gesture is then held. Held, it orbits; and the orbit keeps the target at the side, so the held gesture keeps scoring
near-best and is never dropped: a self-sustaining loop. Not a broken eye, heading or forecaster.
# D49 (registered before running): the homing content says what a gesture does when held, as gestures are held
One change (ATANOR_HOME_HOLD=H, default 1 = as now): the homing score reads each gesture's motion held H = 4 beats (its own one-beat
foresight integrated over 4 beats, the same horizon as E1's foresight), with the same two measures (progress along its own vector,
alignment after the turn). The content becomes truer to how the body acts; no target, no rule; its trust stays learned (LW3).
Runs: a2_moving_food --circ 1, 9104_0, s3_b, 3,000 beats, reps 0-2; one body and 64 bodies; arms H=1 and H=4 (12 runs).
Bars (pooled over the three starts): circling share down >= 30% in both body counts; 64 bodies: deaths and median food wait not worse
than H=1 by > 10%. Met -> adopt into the main line (then 9101 with >= 3 starts, and the viewer). Circling down but life worse -> report.
Circling not down -> the loop is not the one-beat score; next = the hold rule itself (when to think again), registered then.

## D49 result: not met - circling is not down (one body .159 -> .178, 64 bodies .128 -> .125); life about the same
Pooled over reps 0-2 (deaths; median of the three food waits; hungry->food events; mean circling share):
one body H=1 8; 269; 7; .159 | H=4 6; 151; 6; .178. 64 bodies H=1 47; 206.5; 899; .128 | H=4 43; 200.5; 896; .125.
Reading as registered: the loop is not the homing content's one-beat view. My C3 mechanism was a reading of the code, not a measurement:
C1 already showed circling beats are not held more than others (.73-.75 vs .78-.81), and the strong pull decides more of them (.14-.17 vs
.10-.12). Not adopted. Before touching the hold rule, measure what decides a circling gesture.
# C4 (registered before running; judge side only): which part of the score chooses the circling gesture
Mind.record_parts on: at each beat a new gesture is chosen (again), which score part's own top gesture equals the chosen one (pull = relief
memory pull, harm, futile, value, going, plan = homing content), circling vs not, and the parts' spreads across gestures. One body and
64 bodies, rep 0, 3,000 beats, H=1. Readings: one part's top matches circling choices far more than other choices -> that part drives the
loop (fix there, as content); none -> the loop is the held gesture after all and the hold rule is next.

## C4 result: the going organ's homing lean picks ~70-83% of all new choices, circling or not; circling is a state of constant re-choosing
Share of new choices whose part-top equals the gesture chosen (circling vs else): one body going .83 / .80, plan .01 / .03, pull .01 / .03;
64 bodies going .68 / .69, value .05 / .04, pull .03 / .03, plan .02 / .02. Spread across gestures: going 4.7 / 4.2 (one body), 1.9 (64);
plan (own-goal homing) .18; pull 1.2 / .4. New choices: one body 288 in ~450 circling beats (~64%) vs 69 in ~2,550 other beats (~3%).
Reading as registered: no part drives circling more than other choosing - the going lean (which itself reads the homing vector, D46)
decides almost everything. But the second half of the registered reading ("the held gesture") is refuted: circling is where the body
re-chooses nearly every beat. So the loop is the homing lean re-choosing each beat with its target to the side. Suspect: the target
itself moves - the lean aims 4 hops ahead along its own chain of place units, and as the body moves its unit (and so the target) changes.
# C5 (registered before running; judge side only): does the homing target jump while circling?
Per beat: the going organ's target unit changed since last beat; the change of the target's angle in the body frame (|d theta|), circling
vs not. One body and 64 bodies, rep 0, 3,000 beats. Readings: target changes far more often in circling (>= 2x) or |d theta| large
(> 30 degrees median) -> it chases a jumping target (fix: what target the content offers, e.g. its own place units' aliasing); else ->
the vector is steady and the lean's score itself turns it (look at prog/algn with real turns).

## C5 result: the target does not jump (changes 11% vs 7.5% of beats, one body; 14% vs 10%, 64 bodies - under 2x)
|d theta| median 26 vs 2 degrees circling vs else - that is the body's own 30-degree turns, not the target moving. Reading as registered:
the vector is steady; the lean's score itself turns the body. Next suspect: walls. The homing vector is a straight line to a point
4 units ahead; if a wall lies across it, the forecaster says forward gives nothing, so turns and side-steps win, and the body turns and
slides along the wall around a point it cannot go straight to.
# C6 (registered before running; judge side only): is the straight line to its own target blocked by a wall while circling?
Judge's ray from the body along its own target direction (heading + theta): wall nearer than the target's own distance d = blocked; and
the chosen gesture's foreseen forward motion. Circling vs not, one body and 64 bodies, rep 0, 3,000 beats.
Readings: blocked >= 2x more often while circling (or > 60% of circling beats) -> the homing vector aims through walls: what the content
lacks is the way around (the unit chain's next unit when the line is blocked - a content change, registered next); else -> report.

## C6 result: the homing line runs into a wall most of the time - circling or not
Straight line from the body to its own target blocked by a wall: one body .64 circling vs .68 else; 64 bodies .72 vs .62. The chosen
gesture's foreseen forward motion: one body .02 vs .04, 64 bodies .09 vs .09 (cells a beat; a full step is ~.4).
Reading: the registered "> 60% of circling beats" is met, but not as a circling-specific cause: the content aims through walls about
two-thirds of the time everywhere, and the body hardly walks forward at all. The homing vector aims 4 hops ahead along its own chain
(D34c chose 4 before the vector existed, when the going skill walked by place code, not by a straight line). With a straight-line vector,
4 hops ahead is often around a corner. That is a general flaw of the content, and circling is one face of it.
# D50 (registered before running): how far ahead the homing vector aims, now that it is a straight line
One change: the going organ's hops (L1d: 4) - arms 1, 2, 4. a2_moving_food --circ 1 (judge-only measures incl. C7: each circling bout's
own homing distance at start and end), 9104_0, s3_b, 3,000 beats. Fast probe first: rep 0 for one body and 64 bodies (6 runs); if one k
stands out (circling down >= 30% and deaths/wait not worse on 64 bodies), confirm it on reps 1-2 against 4 before adopting.
Readings: smaller k cuts circling and blocking with life no worse -> adopt that k (a designer constant, as D34c's); no k helps -> the
straight-line vector itself lacks the way around: next is the content offering the direction of the next lived unit, not a far point.

## Correction to C4 (found while moving the walk diagnostics into tools/walk_diag.py, 2026-11-27)
C4's "choices" list was written [else, circling], not in the order of the other fields. I read it the wrong way round. Correct: one body
288 new choices in ~2,550 other beats (~11%) vs 69 in ~450 circling beats (~15%); 64 bodies 21,502 else vs 4,007 circling (similar
shares). So circling is NOT a state of constant re-choosing - it is mostly held, as C1's decision sources already said (hold .73-.75).
What stands from C4: the going lean picks ~70-83% of new choices in both. What falls: "the held-gesture reading is refuted". It is not
refuted; D49 (scoring the held gesture over 4 beats) still did not reduce circling, so the hold is not fixed by a longer view of the
homing content alone. C5-C6 are unaffected. tools/walk_diag.py now writes every list as [circling, else]; outputs checked identical to the
old inline code on a 300-beat run (all fields equal).

## D50 result (fast probe, rep 0): no nearer aim helps - 4 hops stays; and C7: circling bouts are real traps
64 bodies (deaths; median food wait; hungry->food events; circling share; line blocked circling/else; C7 bouts: own distance start ->
end, share ending within 1 cell of where it began): k1 67; 291; 221; .152; .36/.28; 1.35 -> 1.34, .90 | k2 31; 239; 279; .147;
.52/.43; 2.47 -> 2.43, .79 | k4 14; 187.5; 320; .124; .72/.62; 4.70 -> 4.66, .86.
One body (1-3 food events a life - too few to read): k1 4 deaths, k2 2, k4 3; circling .23 / .12 / .15.
Reading: a nearer aim blocks less and lives worse (k1 deaths 67 vs 14), so the blocked line is not what traps it (C6's reading falls);
no k cuts circling by 30% with life no worse: not adopted, hops stays 4. The registered "next = direction of the next lived unit" is
answered by k1 itself (aiming at the next unit) - worse. C7 (Copilot's measure): 79-90% of circling bouts end at the same distance -
true traps, not slow detours. Eliminated so far: eye, heading, forecaster, target jumps, held one-beat view (D49), walls / aim distance
(D50). Open (Copilot's suspicion): the target's representation - states the being takes as different that lead nowhere new.
Decision (founder 2026-11-27: focus on what is built): the circling hunt pauses here with this list; the walk is re-examined when the
place memory is rebuilt in M2 (place units are the target's representation).

# R1 (registered before running; founder 2026-11-27: "one operation at a time, like a robot vacuum"): a body that does one thing at a time
One change (ATANOR_ONE_OP=1; RoomBody.one_op, Mind.allowed): the body offers only gestures that step, or turn, or use the hand - never two
at once (26 of 90 combos). A body's make-up, not a behaviour rule: nothing says when to turn or walk. Rationale from C1: the circling
gestures are step-and-turn combos (side-step + turn, forward + turn); held, they orbit.
Runs: a2_moving_food --circ 1, 9104_0, s3_b, 3,000 beats, reps 0-2, 64 bodies and one body; control = D49's H=1 arm (same code path for
the main line, same seeds: 64 bodies 47 deaths, waits 187.5 / 224 / 206.5, circling .128). Bars (pooled): circling down >= 30% and 64-body
deaths and median wait not worse by > 10%. Met -> into the main line and the viewer. Shown in the viewer at once, labelled as a trial.

## R1 result (early verdict, rep 0): fails badly - circling gone but the body stops turning and cannot eat
64 bodies: deaths 251 (control 14), median food wait 392 (187.5), 41 hungry->food events (320); circling .005 (.124). One body: 4 deaths,
no food event. Gestures done: turns 1-3%, steps 83-90% (most of them side-steps), hand 8-9%. Reading: the founder saw it in the viewer
("it does not seem to know how to turn its head"): with step-and-turn combos gone, the grown being strafes toward its targets and almost
never turns - so it rarely faces food, and eating needs the food in front of the hand. Stopped after rep 0 (fast-probe rule); not adopted.
# R1b (registered before running): the robot vacuum proper - one operation at a time and no side-steps (drive or rotate)
One change from R1 (ATANOR_ONE_OP=2, RoomBody.vacuum, 18 of 90 combos): side-steps removed too, so the only way to face a target is to
turn. Fast probe: 64 bodies, rep 0, 3,000 beats, --circ; same control. Readings: deaths <= control x 1.5 with circling down -> run reps
1-2 and the one-body case; else -> a body change needs the being regrown on it (s3_b grew with combos), registered next.

## R1b result (rep 0): fails as R1 - deaths 253 (control 14), 41 food events (320); turns 3.7% of gestures even with no side-steps
The being grown with step-and-turn combos does not take up turning in place when the combos are gone: its value, going skill and
habits were all learned on the old body. Not adopted.
# R1c (registered before running): grow the being in the robot-vacuum body from the start (same recipe as s3_b)
s3_worlds with ATANOR_ONE_OP=2 (drive or rotate, one at a time): 9104_0 9105_1 9106_0 (6,000 beats each, childhood 3,000 at the start,
then 9104_0 again), tag _v -> probe-work/s3_v. Then the fast probe: a2_moving_food --circ 1, 9104_0, s3_v with ATANOR_ONE_OP=2, rep 0,
64 bodies, 3,000 beats, against s3_b's main line (14 deaths, wait 187.5, circling .124). Readings: deaths <= 1.5x and circling down ->
reps 1-2, one body, the viewer; else -> report: the one-operation body is not the way out of the orbit for this mind.

# S1 (registered before running; founder 2026-11-27 on the viewer: "why does it keep going round? if circling gets nothing it should stop")
Found in the code: the homing trust (LW3) is judged only on arrival (relief within 30 beats of reaching the goal unit). A circling body
never arrives (C1: 11% of circling beats at the goal unit), so no broken promise is ever recorded and the trust never falls; and C7 shows
79-90% of circling bouts end no closer. One change (ATANOR_STALL=1, LearnedWeight.stall): the homing content promises that following it
brings the body closer; while a goal is held, every 30 beats the body's own distance to its goal's own place (path organ to the goal unit's kept position - not the 4-hop
target, which moves ahead as it walks; caught in the smoke before any run) is compared with 30 beats before - not closer
by 1 cell -> one broken promise in the same record (nothing new counted as kept). Its own distance only; no judge, no rule of when to stop.
Runs: a2_moving_food --circ 1, 9104_0, s3_b, 3,000 beats, reps 0-2, 64 bodies and one body; control = D49's H=1 arm (64 bodies 47 deaths,
waits 187.5 / 224 / 206.5, circling .128; one body 8 deaths, circling .159). Bars (pooled): circling down >= 30% and 64-body deaths and
median wait not worse by > 10%. Met -> main line and viewer. Shown in the viewer at once as a trial.

# R2 (registered before running; founder 2026-11-27: "grow it again at eye height 1.1 too")
Why: at eye 1.6 (walls 2.0, springs 1.0, 35 degrees up / 22 down) a spring vanishes from the picture within ~1.2 cells - it cannot see what
it is about to eat; E-height (eye 1.1 on the 1.6-grown being) cut deaths 12 -> 7 but missed its docking bar, and a grown being does not
take a changed body well (R1, R1b). One change: the being grown at eye 1.1 from the start, same recipe as s3_b (s3_worlds 9104_0 9105_1
9106_0, tag _e, ATANOR_EYE=1.1; ordinary body, main line). Queued after R1c's growth (GPU kept to two heavy runs).
Then: a2_moving_food --eye 1.1 --circ 1, 9104_0, s3_e, 3,000 beats, reps 0-2, 64 bodies and one body; control = s3_b main line (64 bodies
47 deaths, waits 187.5 / 224 / 206.5, circling .128). Bars (pooled): deaths and median wait better than control by >= 10%, circling not
up. Met -> eye 1.1 becomes the room body's eye (main line, viewer).

## R1c result: the growth itself failed - the being grown in the robot-vacuum body never learned to eat or drink
Growth (s3_worlds, ATANOR_ONE_OP=2): need-directed fills 0 in every stay (s3_b's growth: 2.8-7.6 per 1,000 body-beats), deaths a flat
1.33 per 1,000 (every body dying of drain). Probe: 253 deaths, 35 food events, turns 14% of gestures. Reading: inconclusive about the
body - the growth recipe (childhood, practice, the base being it starts from) does not take in this body at all. The one-operation line
stops here (R1, R1b, R1c); recorded.
## S1, rep 0 (early look): circling not down although the homing trust falls to .14 - and the reason is in the code
64 bodies: 49 deaths (control 14), wait 257.5 (187.5), circling .130 (.124), trust .14 after 2,158 stall-breaks. One body: 1 death (3),
wait 191 (266.5), circling .137 (.152). The learned trust weighs only the own-goal channel (Mind: plan, spread ~.2), while the going
organ's lean - which reads the same homing vector inside going.lean, spread 2-4.7, and picks 70-83% of choices (C4) - runs at full weight
(going_earned is not set in the main line). So since LW3 the being's trust in the homing content has governed the minor channel only.
# S1b (registered before running): the same learned trust weighs the going lean's homing content too
One change (ATANOR_TRUST_LEAN=1): gl x learned_home.w when the going organ walks by the homing vector. Arms after S1 finishes: S1b (trust on
lean, no stall) and S1c (trust on lean + stall), fast probe rep 0, 64 bodies, 3,000 beats, --circ; control s3_b main line (14 deaths,
wait 187.5, circling .124). Bars as S1. If one arm meets them -> reps 1-2 and one body, then main line and viewer.

## S1b / S1c result (rep 0): circling rises when the homing content is weighed down - circling is the default, homing reduces it
64 bodies (deaths; wait; food events; circling; trust end): S1b trust on lean 43; 248.5; 208; .163; .56 | S1c trust on lean + stall
203; 359.5; 134; .225; .00 (control 14; 187.5; 320; .124). Not adopted. Reading: with the homing content at weight 0 (S1c) the body
circles MORE (.225) and dies far more - the circle is not made by the homing vector; it is what the body does when nothing pulls it
well, and the homing content cuts it. Why a circle: ~75% of beats keep the current gesture; 2 of 5 neck options turn (30 degrees) and
5 of 6 leg options move, so a held gesture is often a step-and-turn - and a held turn turns again every beat: an arc, then a circle.
# T1 (registered before running): a turn is one act - a held gesture keeps its walking and hand, not its turn
One change (ATANOR_TURN_ONCE=1; RoomBody.no_turn, Mind.turn_once): a 30-degree neck turn happens on the beat the gesture is chosen (as a head
turn or a saccade is one act); on held beats the same gesture runs with the neck still. The body's motor make-up, not a rule of when to
turn; all 90 gestures stay choosable. Fast probe: rep 0, 64 bodies, 3,000 beats, --circ, s3_b main line; control 14 deaths, wait 187.5,
circling .124. Met (circling down >= 30%, deaths and wait not worse by > 10%) -> reps 1-2, one body, viewer.
## T1 result (rep 0): circling cut by 69% (.124 -> .039) - but the old-grown being lives worse (deaths 44 vs 14, wait 228 vs 187.5)
Bars: circling met; deaths / wait not (worse by > 10%). Not adopted on s3_b. As with R1, a being grown on the old motor make-up does not
live as well in the changed one. The circling itself is gone - the body change does what it was for.
# T1g (registered before running): grow the being with turns as single acts (same recipe as s3_b, tag _t, ATANOR_TURN_ONCE=1)
Queued after R2's growth. Then the same probe with s3_t; bars as T1. Met -> main line (T1 body + s3_t being) and viewer.
Meanwhile the viewer shows T1 on s3_b as a trial (founder wants to see the change).

## R2 result: not met - grown at eye 1.1 it dies less (33 vs 47) but waits a little longer (226 vs 206.5); circling the same
Growth healthy (need-directed fills rise 0.6 -> 8 per 1,000 body-beats across stays, deaths fall to 0, like s3_b). A2, 3,000 beats,
reps 0-2: 64 bodies deaths 2 / 20 / 11 = 33 (control 47), waits 204 / 226 / 234 -> 226 (206.5), circling .121 (.128); one body deaths
5 (8), waits 464 / 503.5 / 355 on 1-3 food events (too few to read). Bars: deaths better by >= 10% - met (-30%); wait better by >= 10% -
not met (+9%). Not adopted as registered; the eye stays 1.6 on the main line. Said plainly: fewer deaths with a lower eye is the second
time (E-height 12 -> 7); the eye height is worth carrying into T1g's successor if T1g is adopted (one change at a time).

# J1 (registered before running; founder 2026-11-27: "its judgement is slow - turn the corner, no food, at once go where it likely is")
Found: when the body reaches the place its own memory says holds relief and nothing comes, nothing happens at once - the relief memory
only fades (.99 a beat), the place values are recomputed every 100 beats, the goal is re-taken from those stale values, and "expected
relief did not come" is not a surprise to the chooser (only foreseen motion errors are). One change (ATANOR_MISMATCH=1): a body that has
been 5 beats at its own goal place, lacking, with no relief of that need -> that place's relief memory for that need is set to the
present (empty), the place values are recomputed at once (64 units, milliseconds), and the body chooses again this beat; its next goal is
whatever its own memory now values most. Its own expectation and its own memory only; no judge, no rule of where to go.
Fast probe: newest viewer arm (s3_e eye 1.1, T1) with and without J1, rep 0, 64 bodies, 3,000 beats, --circ; and the main line (s3_b) with
and without J1. Bars: deaths and median food wait better by >= 10% in both pairs. Shown in the viewer at once (newest arms together).

# P2 (registered before running; founder 2026-11-27 on the viewer: "right up against it the box is just hidden - loosen the head up / down
# a little; the eyes catch first and the head follows")
One change (ATANOR_PITCH=1; RoomBody.pitch): the neck's up / down options, which did nothing in the room, tilt the view 10 degrees a
gesture, between 15 degrees up and 30 degrees down (start level; reset at birth). The eye's fovea and rings already move by the reflex to
picture change inside the frame (eyes first); the head now can follow down. No rule of when to look down. Shown in the viewer at once with
the newest arms; measured on the same fast probe as J1 (rep 0, 64 bodies, s3_e eye 1.1 + T1 + J1, with and without P2), and on a
being grown with it later if it is adopted.

## World fix 2 (founder 2026-11-27 on the viewer: "is the wall behind the box opened on purpose?") - no: a render bug
RoomBody.render stopped each ray at the first non-floor cell, springs included; a spring is 1 cell high, so above it the picture showed
open sky where the wall behind should stand (checked: standing 0.6 cells from water, facing it, eye 1.1 - 1,632 sky pixels in the centre
columns; with the fix 362, the sky above the wall's top). Fix (ATANOR_RENDER_FIX=1; room3d_gpu.World.cast(through=...)): a second ray
passes springs and draws the wall behind them. A world-side correction (the world looked wrong), not a change to the being. On in the
viewer at once; default off until a check that the main line is not worse (as world fix 1).
P2 amended before any run: the body's head-tilt sense (contract slot 4, zero in the room until now) carries its own pitch, so the being
feels where its head points (as the Minecraft body's tilt does).

# M1d (registered before running; founder 2026-11-27 on the viewer: "it hardly leaves home")
Found: the place units' own path positions (Going.Pu, the homing positions) are not part of the saved being (going.pt predates the homing
vector) - every life starts with none, and a goal unit with no position is walked toward the birth point (gate 2 run 1's bug). With 64
bodies the positions fill within beats; a lone body fills them slowly, so its homing walks it back home. One change: train many, live as
one, for place too - a 64-body life writes Pu / Pn (a2_moving_food --save-place), the next life starts with them (ATANOR_PLACE_FROM), and
keeps learning them. With M1a's carried trust (ATANOR_TRUST_FROM) for the same being. Viewer at once; measured on one body, reps 0-2,
against the same arm without carry.

# A1 (registered; founder 2026-11-27 + Copilot: "vision is there, attention is not - build gaze attention now")
The gaze has moved only by a reflex to picture change (bottom-up: when it turns, the sky-wall edge moves most, so it looks at the sky).
One change (ATANOR_ATTEND=1; eye_gpu.RetinaGPU): the eye keeps a short trace of the colours in view (12 x 12 places); when the body's own
insides rise (the bedrock, read in Organs), colours that were in view before gain relevance, and slowly lose it when in view without
relief. The gaze goes to the centre of (picture change + learned relevance of what is where), each normalised. No colour, object or target
named; the only teacher is its own relief. Viewer at once; measured with the newest arms, with and without A1 (rep 0, 64 bodies).

## J1 result (fast probe, rep 0): met in both pairs - judging again at once when expected relief fails
64 bodies, 3,000 beats (deaths; median food wait; food events; circling; mismatch events):
- s3_b main line: without J1 14; 187.5; 320; .124 | with J1 8; 163.5; 336; .134; 207 -> deaths -43%, wait -13%.
- s3_e (eye 1.1) + T1: without J1 51; 249; 281; .034 | with J1 11; 179; 332; .036; 312 -> deaths -78%, wait -28%.
Bars (deaths and wait better by >= 10% in both pairs) met on rep 0. Next: reps 1-2 for both pairs, then into the main line.
Side: T1 with the eye-1.1 being keeps circling at .034-.036 (T1's -70%), and J1 removes most of T1's cost in deaths (51 -> 11).
## T1g, rep 0 (being grown with single-act turns): 75 deaths, wait 289, circling .040 - grown with T1 it lives worse than s3_b's main line
(14) and worse than T1 on the eye-1.1 being; reps 1-2 running. Reading after all three.

## T1g result: not met - the being grown with single-act turns lives worse (deaths 75 / 47 / 59 = 181 vs s3_b main line 47)
Circling .037-.040 (T1's cut holds), waits 289 / 215 / 259.5. Growth healthy (fills 4-8 per 1,000). The best arm so far remains the eye-1.1
being + T1 + J1 (rep 0: 11 deaths, wait 179, circling .036); its reps 1-2 come with J1's confirmation.
# IM1 (registered before running; founder 2026-11-27: "attach the wall map and the imagination organ now")
Checked first: the being's learned depth sense cannot carry a wall map - against true wall distance it reads close walls as far (median
estimate 25 at 0-1 cells, corr -.51); not usable. Built instead from what it knows for sure: Going.wall_map_observe - a fixed 64 x 64 map in
its own path frame: free where it walked; a wall where its own forecaster foresaw a step and its own felt motion stayed ~0 (pushed, did
not move). Judge check after 400 beats, 64 bodies: 32 of 38 wall cells on true walls, 56 of 70 free cells on true floor (rounding at
cell borders). Imagination (ATANOR_IMAGINE_MAP=1): the homing content walks its own map in its head - the distance from each place to its
target around the walls it knows (unknown cells passable) - and offers per gesture how much its own foresight (held 3 beats) shortens that
imagined way, and which way the imagined route leaves from here; the same two measures as before, now around walls instead of through
them (C6: the straight line was blocked 2/3 of the time). Content only; its trust learned as before. Fast probe: newest arm (s3_e eye
1.1 + T1 + J1) with and without IM1, rep 0, 64 bodies, 3,000 beats; bars: deaths and wait better by >= 10%. Viewer and dashboard at once
(the dashboard map now shows its own walls).
## IM1 result (fast probe, rep 0): deaths 8 vs 11 (-27%), wait 178 vs 179 (same), food events 308 vs 332 - not met (wait bar)
The imagined route around its own walls does not shorten the food wait in A2 on rep 0; deaths fewer. Not adopted; kept on the viewer as the
newest arm. A2's corridors are short and the map fills only as walls are bumped; the place where routes around walls should matter more is
A3 (gate 2), registered after J1's confirmation.
# J1 confirmation (registered): reps 1-2 for both pairs (s3_b main line +-J1; s3_e eye 1.1 + T1 +-J1), 64 bodies, 3,000 beats.
Pooled over reps 0-2, the same bars. Met -> J1 into the main line (ATANOR_MISMATCH default 1).

## J1 confirmation result (reps 0-2 pooled): met in one pair, not the other - not adopted alone
64 bodies, 3,000 beats (deaths per rep; total; median of the three waits):
- s3_b main line: without J1 14 2 31 = 47, 206.5 | with J1 8 14 25 = 47, 198 -> deaths 0%, wait -4%: not met.
- s3_e (eye 1.1) + T1: without J1 51 15 26 = 92, 235 | with J1 11 18 18 = 47, 199 -> deaths -49%, wait -15%: met.
Reading: rep 0's large gain on the main line was a lucky start; on the plain main line J1 is within noise. Where the body turns once (T1),
J1 halves the deaths: judging again at once matters when the body no longer circles in place. Not adopted alone (bar: both pairs).
## The newest combination against the main line (same reps, pooled): meets T1's registered bars
s3_e eye 1.1 + T1 + J1 vs s3_b main line: deaths 47 vs 47, median wait 199 vs 206.5, circling .036 / .034 / .036 vs .124-.134 (-72%).
T1's bars (circling down >= 30%; deaths and wait not worse by > 10%) are met by the combination over three starts. Decision: the
combination becomes the room main-line recipe (being s3_e, eye 1.1, ATANOR_TURN_ONCE=1, ATANOR_MISMATCH=1; env defaults left off so older
runs stay reproducible; CURRENT_STATE records the recipe). Said plainly: three changes were adopted together because each was tested in
this order and the combination is what met the bar; their separate shares are T1 (circling), J1 (deaths, given T1), R2 (deaths -30%).

# Gate 2, run 3 (registered before running; founder 2026-11-27 "Yes, run gate 2"): the imagined route around its own walls, in A3
Theory: in A2 the corridors are short, so routes around walls barely differ from straight lines (IM1 rep 0: wait same). In A3 every
spring is out of view behind a doorway and the straight line from the stem to a far corner is blocked by walls most of the way; if the
imagined route (Going.imagine_route on its own wall map) carries homing content around walls, journeys should end sooner here.
Runs: a3_rooms, being s3_e at eye 1.1 (--eye 1.1), with the adopted room recipe (ATANOR_TURN_ONCE=1, ATANOR_MISMATCH=1), 6,000 beats,
64 bodies, true world, seeds 9301, 9302, 9303; arms R (recipe) and RI (recipe + ATANOR_IMAGINE_MAP=1). 6 runs, serial.
Bars, pooled over the three starts: (1) gate 2's own (second-half deaths <= 32 per quarter, fills of each kind >= 200 per start);
(2) the frame: RI's total deaths and the median waits of both kinds better than R's by >= 10%. Readings: (2) met -> IM1 into the room
recipe and MineLand check; (1) met -> gate 2 passed. (2) not met -> the imagined route does not move journeys; report how much of its own
map is filled and how often the imagined first step differs from the straight one. Context, not a bar: gate 2 run 2's M (s3_a, 1385 deaths).
Gate 2 budget: this is run 3 of 5.

## Gate 2 run 3 result: not met - the imagined route does not move journeys in A3 (deaths -3%)
s3_e eye 1.1 + T1 + J1, 64 bodies, 6,000 beats (deaths by quarter; total; water fills / median wait; food fills / median wait; trust end):
| seed | R recipe | RI recipe + IM1 |
|---|---|---|
| 9301 | 128 124 116 115; 483; 195 / 152; 228 / 236; .34 | 128 121 113 110; 472; 199 / 140; 238 / 320.5; .41 |
| 9302 | 128 121 117 124; 490; 184 / 81; 219 / 201; .42 | 128 125 116 103; 472; 227 / 137; 194 / 262; .45 |
| 9303 | 128 122 110 116; 476; 172 / 220.5; 269 / 170; .40 | 127 122 115 99; 463; 196 / 236; 320 / 143.5; .45 |
| pooled | 1449 | 1407 (-3%) |
Bars: (1) gate 2's own - not met (second-half deaths 99-124 a quarter vs <= 32; fills near 200). (2) RI vs R by >= 10% in deaths and both
waits - not met (deaths -3%, waits mixed). Context: gate 2 run 2's M (s3_a) 1385 - the new recipe does not change A3. Gate 2 budget: 3 of 5.
Reading as registered: the imagined route does not move journeys. What it was (measured after, judge side - see G2L below): the place units
were not this world's.

# G2L ladder (judge-side diagnostics, never a pass; registered as diagnostics 2026-11-27 night, founder: "re-examine the whole")
Rung 1 - a scripted walker (turn toward the given vector, else forward and reach) with the judge's vector, 64 bodies, 3,000 beats, A3 9301:
way around the walls (next cell on the true shortest way) - deaths 0, fills water 1,408 / food 1,344; the straight vector to the spring -
deaths 256, food 0. The world and body are sound; in A3 going around walls is everything.
Rung 2 - the being's own choice with the judge's way-around vector as its homing content (Going.oracle; the rest of the being as is), 3,000
beats: deaths 230 vs 252 without (-9%), trust .17. The being does not follow correct content. Choice re-decides only on surprise or a big
gap (dashboard: ~8% of beats) and otherwise holds its gesture.
Place units in A3 (judge side, s3_e's saved unit centres over every A3 cell): all 64 were used in growth (used = 64, no birth possible);
34 cover A3, 30 lie nowhere in A3; the far rooms are 2-3 units each (unit 55 = the water room + its doorway + the corridor's left end).
Dying bodies' goals (first 900 beats, 64 deaths): all at a unit no body has stood in in this world. Full 3,000 beats: 189-192 of 230-252.

# R1 (registered before running; EMERGE_PLAN "전체 재정비"): place remapping with a fixed number of units
One change (ATANOR_REMAP=1; Going._remap): when a body stands farther than one cell's worth of code (rad, the birth rule) from every unit and
all KU units are used, the unit longest unvisited - if longer than its own map's memory span 1 / (1 - decay) = 2,000 beats - is cleared and
placed here (code, relief memory, crossings, homing position afresh). At a life's first beat in a world every unit counts as last visited one
span ago (it comes from elsewhere). Nothing named; which units are used is its own walking. Known cost: the old world is forgotten (R2's job).
Gate 2 run 4: a3_rooms, s3_e eye 1.1 + T1 + J1, 6,000 beats, 64 bodies, seeds 9301-9303; arms R (= run 3's R, reused) and RM (+ ATANOR_REMAP=1).
Bars as run 3: (1) gate 2's own; (2) RM's total deaths and both median waits better than R's by >= 10%. Also report: remaps, share of dying
bodies' goals at units never stood in (run 3's R: ~80%). Readings: (2) met -> R1 into the room recipe, then R2 (world sets, sleep) and
MineLand; (2) not met with the never-stood-in share near 0 -> place was not the bottleneck alone - rung 2b (choice) decides the next build.
Rung 2b (diagnostic, with run 4): the judge's way-around vector + every body chooses afresh every beat (Mi.force), with learned trust and at
full weight - does the being follow correct content when it re-decides?
## R1 first look (one start, 3,000 beats, 64 bodies; not the registered run): "where" is fixed, "getting there" is not
RM (ATANOR_REMAP=1) vs the same arm without (g2l o0): deaths 240 vs 252, fills water 74 vs 39, food 66 vs 48, remaps 38. Dying bodies' goals:
at the right spring's unit 144 of 240 (without: 0), wrong 32, never stood in 64 (all in the first life, before remapping took hold).
## Rung 2b result: the being lives on correct content only when it re-decides AND the content keeps its full weight
Judge's way-around vector as homing content, 3,000 beats: every body chooses afresh every beat + learned trust - deaths 64 64 64 64 = 256,
trust .14 (worse than holding: the trust has sunk, so the content barely counts and fresh choices go elsewhere); every beat + full weight
(ATANOR_LEARNED_TRUST=0) - deaths 64 64 0 2 = 130, water 254 fills / wait 70, food 230 / 96: second half 2 deaths (gate 2's own bar is
<= 32 a quarter). Two holes on the choice side: (a) the learned trust sinks in A3 (.14-.17; promises are judged at arrival at a goal unit,
and the goals were old-world units never reached), (b) holding. Next diagnostics (running): oracle + full weight without forcing (is (b) a
hole on its own?); R1 + full weight with and without forcing (rung 3: its own content with both fixes).
## Rung 2b/3 diagnostics (one start, 3,000 beats): full weight matters most; forcing is not the fix; R1 at full weight -24% deaths
- judge's way-around vector, full weight, no forcing: deaths 64 30 22 15 = 131, water 255 / 193, food 185 / 260 - lives (holding costs
  waits, not lives: forcing gave waits 70 / 96).
- R1 + full weight + forcing every beat: 256 deaths, remaps 21, every dying goal never stood in - forcing with its own content breaks it.
- R1 + full weight, no forcing: deaths 64 40 39 49 = 192 (R1 with learned trust 240; neither 252), water 211 / 150, food 111 / 341; every
  dying body aimed at the right spring's unit (192 / 192). It knows where and still dies on the way. Rung 1 says what kills on the way in
  A3: the straight vector (the homing vector aims at a unit `hops` ahead on its lived chain, then straight - and R1's new units have few
  lived crossings yet). Next (running): R1 + IM1 (its own way around its own walls) at full weight and with learned trust.
## R1 + IM1 (one start, 3,000 beats): IM1 still does not help even with the right goals
R1 + IM1 full weight: deaths 64 63 49 35 = 211 (R1 full weight without IM1: 192), water 175 / 271, food 61 / 350; dying goals right 161 / 211.
R1 + IM1 learned trust: 253, trust .27. IM1's own wall map + BFS does not carry what rung 1's true way around carries (131); left for later.
Fetched (founder approved): Astra's R2 prototype, LOKI c7c304c (loki_memory/place_bundles.py) into ext/LOKI-v13 -
kept off; R1 vs R2 on the same being and starts after gate 2 run 4.

# Gate 2, run 4 (registered before running): R1 place remapping, homing content at full weight
Arms on s3_e eye 1.1 + T1 + J1, a3_rooms, 64 bodies, 6,000 beats, seeds 9301-9303: R (= run 3's R, reused, learned trust on) and RW
(ATANOR_REMAP=1 + ATANOR_LEARNED_TRUST=0). Two changes against R, said plainly: R1 makes the goals this world's; the learned trust was
adopted (LW3) to distrust the old map, which R1 now replaces - and in A3 that trust sinks (.14-.39) because promises are judged by arrival at
goals that were unreachable. Rung 2b and the one-start look show full weight is what lets correct content work (130-192 vs 240-256).
The trust question is not closed: if RW meets its bars, the next registered step is a fairer trust rule (contingency, followed vs not
followed) that must match RW without fixing the weight by hand.
Bars, pooled: (1) gate 2's own (second-half deaths <= 32 per quarter, fills of each kind >= 200 per start); (2) RW's total deaths and both
median waits better than R's by >= 10%. Report: remaps, dying bodies' goals (right / wrong / never stood in). Budget: run 4 of 5.
## Confound found (my error, said plainly): with ATANOR_LEARNED_TRUST=0, J1 (and S1) were silently off
In Mind.after, J1's block sat inside the learned-trust block, so every run without learned trust also ran without J1: the R1 full-weight
diagnostics (r1w 192, r1iw 211, o2w, o2fw) and gate 2 run 4's RW arm (launched before the fix; its processes run the old code). RW is
therefore "R1 + full weight - J1" against R "learned trust + J1". Fixed (mind.py): J1 and S1 run whenever a goal is held, trust or not;
learned-trust runs are unchanged (same code path). Run 4 is judged as registered, with this stated next to its result.

# TC1 (registered before running): the homing trust by contingency, not by arrival
LearnedWeight mode "cont" (ATANOR_TRUST_MODE=cont): on every beat the homing content is held, did the gesture go its way (its content for the
done gesture > 0)? Each body keeps two traces fading over ~30 beats (followed / not followed); a relief event (as LW3) credits both; each
credit is divided by its own lived opportunity; w = p(relief | followed) / (p(relief | followed) + p(relief | not followed)); .5 = no
difference. Rescorla 1968; ANCCR. Reward only its own wholeness; no fixed weight.
Runs (after gate 2 run 4, J1 fixed): a3_rooms, s3_e eye 1.1 + T1 + J1 + R1, 64 bodies, 6,000 beats, seeds 9301-9303; arms RW2 (full weight)
and RT (TC1). Bar (non-inferiority, pooled): RT's deaths and both median waits within 10% of RW2's, and RT's trust above .5 at the end in
every start. Met -> TC1 replaces LW3 as the homing trust (the weight learned, not fixed); not met -> report its path and what it learned.

## Gate 2 run 4 result: not met, narrowly - deaths -13%, water wait -32%, food wait -5% (bar: all three >= 10%)
RW (R1 + full weight; ran without J1 - see the confound above), 64 bodies, 6,000 beats (deaths by quarter; total; water fills / median wait;
food fills / median wait; remaps; dying goals right / wrong / never stood in):
| seed | RW | R (run 3) |
|---|---|---|
| 9301 | 104 88 102 40; 334; 488 / 103.5; 376 / 198; 39; 334 / 0 / 0 | 483; 195 / 152; 228 / 236 |
| 9302 | 125 90 117 95; 427; 416 / 116.5; 242 / 190.5; 34; 361 / 2 / 64 | 490; 184 / 81; 219 / 201 |
| 9303 | 128 121 125 128; 502; 281 / 76; 92 / 167.5; 34; 357 / 81 / 64 | 476; 172 / 220.5; 269 / 170 |
| pooled | 1263 (-13%); waits (median of starts) water 103.5 vs 152, food 190.5 vs 201 | 1449 |
Bars: (1) gate 2's own - not met (9301's last quarter 40, nearest yet to <= 32; 9303 food fills 92). (2) deaths -13% met, water wait -32% met,
food wait -5% not met -> not met as registered. Gate 2 budget: 4 of 5 used.
Reading: R1 makes dying bodies aim at the right spring (1,052 of 1,263; run 3's R mostly at units never stood in) and cuts deaths and the
water wait; it is uneven by start (9301 learns the room - deaths fall to 40 in the last quarter; 9303 does not improve, 81 wrong goals).
RW ran without J1, so the registered TC1 comparison (RW2 full weight + J1 vs RT contingency trust + J1) also shows what J1 adds back.

# R2 wired (founder 2026-11-27: "attach R2 now and show it on the viewer") - Astra's place bundles, LOKI c7c304c, behind ATANOR_R2=1
Going._r2_observe: Astra's PlaceBundles (64 units shared by all worlds; relief and walked crossings per context, 3 bundles) takes over place
learning; Going reads its snapshot (C, R, Vn, T, Pu) every beat. Inputs are the being's own: path code, inside rises per channel, and a
blocked move (its forecaster foresaw a step, its path sense did not move). The grown being's map is imported as context 0; each unit's
place is read from its own path code (odometry). Consolidation (sleep) every 100 beats with the map's refresh - an interim stand-in.
J1's erasing of a place's relief is overwritten by the snapshot (R lives in the bundles) - J1 is weaker under R2.
First look (64 bodies, 1,200 beats, A3 9301, TC1 + J1 + T1; not a registered run): fills water 6 / food 19, deaths 64 in the third quarter
(the first lives), dying goals: none at units never stood in (the old world's relief is no longer read; R1's first lives: all 64), all 64
"wrong". Churn: 2,283 unit recycles in 1,200 beats (64 bodies bumping walls -> blocked moves count as informative and lower the recruit
threshold) and 9 bundle overwrites - Astra's tests were one body. Registered comparison R1 vs R2 to follow (same being, starts, recipe).
## P2b (founder 2026-11-27: "the head goes down on purpose and comes back to facing ahead, as a person's does - is that in?") - it was not
P2 kept the pitch where the last neck gesture left it, so the being (grown without pitch; neck 3/4 did nothing in its growth) random-walked
its head to the limits and looked at the floor for long stretches (the all-green picture on the viewer). Body change (ATANOR_PITCH_RETURN=1,
room_body.step): a head not held up or down this beat drifts back toward level by x .7 a beat (~1 s), the neck's own tone - body mechanics,
not a choice. Viewer at once; P2 + P2b stay trial flags until measured (pitch off vs P2 vs P2 + P2b, rep 0, 64 bodies, A2).

## TC1 comparison result (J1 decoupled, R1, 6,000 beats; RW2 9302 crashed without a trace and is being rerun): not met - and two findings
RW2 (R1 + full weight + J1): 9301 126 106 102 103 = 437 (RW without J1: 334), water 372 / 126.5, food 220 / 239, J1 fired 803;
9303 128 x 4 = 512, no fills, J1 fired 3,248 (RW: 502). RT (R1 + TC1 + J1): 453 / 456 / 469; trust ends .26 / .28 / .35 (path .5 -> ~.27).
(1) J1 hurts under R1: it erases a place's relief after 5 lacking beats at its goal unit, and with new, coarse-to-fine remapped units the
body is "at" its goal unit while the spring is still a cell or two away - it erases the right memory (9303: 3,248 erasures, no fills).
(2) TC1 as built is unfair to the homing content (my design flaw): drinking / eating gestures are not "going the homing way", so the
relief that comes while reaching at the spring credits "not followed" - p(relief | not followed) > p(relief | followed), trust < .5.
Not adopted. A fair version must judge the journey (the beats that brought the body to the spring), not the reaching beat.
Found in the code (Going.lean_to): when there is no lived chain of crossings from where it is to its goal, the homing content is zero -
R1's new units have few crossings, so a body knowing where to go gets no direction there. IM2 (ATANOR_IMAGINE_GOAL=1, with IMAGINE_MAP):
then the way is imagined on its own wall map to the goal itself. Diagnostic (one start, 3,000 beats): RW's recipe with and without IM2,
counting goal-held beats with no lived way.

# S5 spatial tests (registered before running; founder 2026-11-27: "build the shortcut and detour tests now") - judge side, tools/s5_space.py
World: 16 x 16 room, a central block (rows 4-11, columns 3-12); food top middle, water bottom middle, birth below the block; two ways round.
After 3,000 beats of living, for every body and its rebirths: shortcut - a 2-wide corridor opens straight through the block (way to food
~22 -> ~11 cells); detour - the side used more for food is walled (2 cells across the side corridor). 2,000 beats after. 64 bodies, seed 9501.
Arms: RW's recipe (R1, full weight, J1 off, T1, eye 1.1, s3_e) with and without IM2. Read-outs: which way food journeys came (left / right /
gap), beats to the first food journey through the gap, deaths and food wait before / after.
Readings (Tolman 1948): shortcut - a share of food journeys through the gap >= 50% within the 2,000 beats = it uses space, not only a lived
chain; detour - food fills after >= 50% of before and deaths after not above before's rate = it goes round. Expected for now (said before
running): the shortcut fails - its wall map keeps the block as wall until it walks there, and nothing it sees corrects the map.
## IM2 diagnostic (one start, 3,000 beats): the "no lived way" case is only 10% of goal-held beats; IM2 makes it worse
RW recipe without IM2: deaths 64 40 39 49 = 192 (reproduces r1w exactly), goal-held beats 172,951, with no lived way 17,711 (10%);
with IM2: 64 64 55 40 = 223, water 117 / 263, food 75 / 330. Reading as set beforehand: the path layer's "no way" is not the main gap -
90% of the time a body with a goal has a lived way and still dies on it. What remains on the way (rung 1: the straight vector is lethal in
A3): the lean aims `hops` = 4 units ahead on its chain and then straight, which cuts corners through walls in A3's doorways. Diagnostic
(running): hops 1 and 2 on the RW recipe. Then S5 (shortcut / detour) as registered.

# B0 (Plan B first step; founder 2026-11-27 "Yes, build B") - work in progress, NOT working yet, behind ATANOR_B0 (default off)
Going.b0_foresight + a hook at the end of Mind.choose: while a goal is held, each gesture is scored by imagined wholeness (1 - mean squared
deficit) at a horizon - its own forecaster's direction for the gesture, its own free pace and felt drain (learned in observe), then the
best of 12 imagined headings walked `hold` beats, then the imagined way left on its map (ATANOR_B0=own: its wall map; =oracle: the judge's
true field, a ladder rung, never a pass). State at stop (4-body debug, oracle map): bodies leave the stem at first and then stand still
choosing gesture 0 (ties between candidates near walls; argmax takes the null gesture), and the GPU ran out of memory with the viewer, the
hops diagnostic and S5 running. Next: break ties toward moving gestures / check the wall stop, rerun the ladder (oracle map -> own map)
when the GPU is free; then S5. Nothing measured yet.

# W0 (registered before running; founder 2026-11-27 "run the smallest world-model test now"; Copilot's three powers: prophet / judge / executor)
Prophet: the being's own learned forecaster (core.foresee: next senses per gesture), rolled 20 beats for 9 futures made of its own gestures
(walk on; turn 1, 2, 3 or 6 times left or right, then walk). Judge: its own wholeness in the imagined end, plus lack x what its place
memory holds at the imagined place for the lacking channel. Executor: the first 4 beats of the best future. Called only while it lacks (a
goal is held) and its last plan has run out; habit (the main line's choice) otherwise. ATANOR_W0=1, default off. Nothing from the judge.
Runs: RW's recipe (R1, full weight, J1 off, T1, eye 1.1, s3_e) with W0 - S5 shortcut and detour (seed 9501, as registered) and A3 9301
3,000 beats (without W0: 192 deaths).
Pass (the only one that counts, set by the founder's side before running): the shortcut is taken - >= 50% of food journeys through the gap
after it opens, where the arm without W0 does not. Fold: survival numbers move a little and the shortcut is not taken.
Expected (said before running): fail - a 20-beat roll of a one-beat forecaster blurs, and nothing tells it the block has opened.

# E1 control arm (registered before running): Astra's one-step prototype (LOKI 27f33dd, loki_memory/embodied_choice.py; fetched, approved)
Astra's own synthetic result: oracle ladder 24/24, first-opened shortcut 24/24, familiar detour (first step away from the spring) 0/24 - and
Astra's point: a one-step predictor passes the shortcut, so the shortcut is not evidence of multi-beat foresight; the detour is.
Wired as ATANOR_E1=1 (Mind): EmbodiedChoice with the being's own path position (2 numbers) as "path" and its own heading (cos, sin) as the
sense; one instance for the mind, a transition per living body per beat. Same calling rule as W0 (a goal held and a remembered relief
place; habit otherwise). Runs: as W0 (S5 shortcut, S5 detour seed 9501; A3 9301 3,000 beats), RW's recipe.
Amended yardstick (after Astra's report, before any W0 result was read): W0 is judged by the shortcut as registered, but multi-beat foresight
counts only if W0 beats E1 on the detour (food fills after the block and deaths). W0 ~ E1 on the detour -> its 20-beat roll does nothing.

## S5 baseline results (RW's recipe, seed 9501; before / after the change: deaths, food fills, median wait, ways left / right / gap)
shortcut: without IM2 256, 0 | 80, 192, 152.5, 42 / 36 / 114 (never found food before the gap - not a shortcut test); with IM2 105, 227, 157,
91 / 136 / 0 | 0, 217, 55, 73 / 54 / 90 (41% through the gap, first at 36 beats; bar 50% - not met, near). detour: without IM2 no food at
all; with IM2 (right side walled) 105, 227 | 40, 195, 177, 176 / 18 - goes round (86% of fills kept, death rate not up): met.
Caveats: the gap lies on the straight line birth -> food (path integration alone can take it); the detour's two ways are equal, so no first
step away from the goal is needed. IM2 helps in this open room and hurt in A3.

# S5 strong detour (registered before running; Copilot / Astra: "the first step must go away from the goal")
tools/s5_space.py --test strong: the body is born inside a pocket (walls above, left, right; open only at the bottom), the food straight
ahead beyond the pocket's top wall, water below. Every life must first walk away from the food to leave the pocket, then go round a side.
No world change; 5,000 beats, 64 bodies, seed 9501, RW's recipe. Arms: plain, IM2, W0, E1 (Astra's one-step control).
Read-outs: food fills and deaths by half, beats from birth to leaving the pocket (median, by half), share of hungry beats at the pocket's
top. The claim "it gives up a near gain for a later one" needs: an arm with food fills >= 200 in the second half and deaths in the second
half below E1's by >= 30%. Expected (said before): E1 fails as in Astra's synthetic test; W0 fails (blur); IM2 may pass once its wall map
holds the pocket (walls are learned by bumping).
Amended before any run (founder 2026-11-27: "verify the likely failures fast and move on"): W0's and E1's queued long runs stopped unread;
the strong detour goes first as a fast probe - 2,000 beats (1,000 + 1,000), four arms at once. A clear failure here closes an arm; only an
arm that lives gets the registered 5,000-beat run.

## Strong detour, fast probe (2,000 beats = 1,000 + 1,000, 64 bodies, seed 9501; deaths, food fills, median wait by half)
plain 64, 1 | 44, 49, 332 (hungry beats at the pocket's top 28%); IM2 64, 0 | 64, 0 (pocket top 4%, leaves the pocket in 10 beats - and
never finds the food at all); W0 63, 12 | 49, 53, 113 (pocket top 41%); E1 (Astra's one-step control) not finished - its per-body loop is
slow with 64 bodies. No arm lives: in 1,000 beats a body has ~1.5 lives, and the food has to be found first. Expected "IM2 may pass" was
wrong: with no food yet found there is no food goal for it to imagine a way to. W0 does not differ from plain enough to say anything.
Reading: the strong detour as built mixes two things - finding the food the first time and going round to it. Nothing closed, nothing passed.

# SM1 seen map (registered; founder 2026-11-27: "does what it sees enter its map? build it now and show it")
Going._seen (ATANOR_SEEN=1, with the wall map): a small net from a 12 x 20 picture to "how far ahead is free", grown from scratch, taught
only by its own feet - pictures of the last 32 beats facing the way it is going are paired with how far it then got (exactly at a stop, at
least that far while walking). Once its own error on new stops is under a cell (and >= 300 stops), looking writes its map: free as far as it
expects, a faint wall where it expects a stop (weaker than touched; looking through a touched wall clears it). No geometry given.
Smoke (64 bodies, 600 beats): 232 stops, its error 3.3 cells - not yet writing. Viewer at once. To measure: its error over a 6,000-beat
life; then strong detour and the S5 shortcut with the gap off the straight line.

# SM2 seen relief (registered; founder 2026-11-27 on the viewer: "the water is in view and it does not look at it")
Going._seen_relief (with ATANOR_SEEN=1): when an inside rises, the pictures of the last 32 beats that were facing the place where it rose
learn "relief of this kind lies ahead, this far"; pictures kept 32 beats with no relief learn "none". Once it has 200 such pictures and
calls > 70% of new ones right, looking alone writes an expected relief (fainter than lived) into its place memory at the place it expects,
with that place's position - a spring it sees can become its goal before it has drunk there in this world. Teacher: its own insides and
path sense. Smoke: runs; nothing learned in 1,500 beats of A3 without a fill. To measure with SM1 (long life, then S5).

# F100 (registered; founder 2026-11-28: "decide the field of view by generality - glasses, ordinary cameras" -> "go ahead")
Looked up: Rokid Glasses camera 109 degrees, Ray-Ban Meta (Gen 2) 100 (one regional page), HP webcams 66-92 diagonal; Minecraft's default
~100 across. The room eye was 82.6 degrees across (256 px at the Minecraft focal length; I had said 80). Change: ATANOR_FOV=100 sets the
room eye's horizontal field of view (room_body.FY); unset = as before, so every earlier run reproduces.
Growth: s3_worlds 9104_0 9105_1 9106_0, tag _f, ATANOR_EYE=1.1 ATANOR_FOV=100 (as s3_e's growth but for the field of view; ordinary body).
Then the seen-map / seen-spring eyes grown on it in a 64-body life (a2_moving_food 9104_0, 6,000 beats, --save-seen) and carried.
Check before use: s3_f against s3_e on A2 9104 (64 bodies, 3,000 beats, T1): deaths and food wait not worse by > 10%; share of beats with
the whole picture one wall colour (judge side) lower. The 82.6-degree seen-eye training (running) only answers "can it be learned at all".

# Fetched (founder approved, 2026-11-28): Astra's gut-feeling prototype, LOKI de50f9f (loki_memory/somatic_readout.py) - kept off
Astra's result (synthetic, 24 wirings x 2 needs): on a fork whose first 20 beats are alike and whose relief differs at beat 24, the fast
readout alone 48/48; erased 23/48, pairs shuffled 22/48, random 25/48; in the familiar fork the slow readout was never called; with the look
kept and the effect flipped the first choice was wrong 24/24, recovering 1% -> 4% -> 27% -> 96% over four blocks of four.
How it is to be wired (registered before building; G1): not per gesture - a held gesture's change of the insides is drain alike for all
gestures except at a spring, where the pull already works. The unit of a gut feeling is a journey: cue = where it is (its place unit's own
position) and what it lacks, action = which remembered place it sets out for, outcome = how its insides changed from setting out to the
journey's end (arrival, giving up, or death), drain on the way included. Goal choice then asks the gut, not "the highest relief memory for
the lacking channel": among its few best-remembered places per channel, the one whose remembered journeys leave it most whole. Where the
gut has no record (confidence low) the choice falls back to the relief memory. Tests: ties between two remembered places (near small, far
large) - choice follows past journeys >= 80%; erased / shuffled gut -> as the relief memory alone. After F100's check.
## SM1 / SM2 grown in a 64-body life (A2 9104, 6,000 beats, s3_e, eye 1.1, field of view 82.6): both learn
Seen map: its own error on new stops .68 cells (bar < 1) over 2,062 stops; it wrote its map 243,061 times. Seen spring: 88% of new relief
pictures called right (bar > 70%) over 12,355; 28,876 writes into its place memory. Saved to probe-work/s3_e_seen.pt and carried into the
viewer's one body (ATANOR_SEEN_FROM). Not yet measured: whether they hold at a place never seen (Astra's second condition), and what they do
to a life (deaths, waits) - both with the strong detour's three conditions. Head pitch is off on the viewer for now: these eyes were grown
with a level head.

# TF1 touch feel (registered; founder 2026-11-28: "it backs into something and does not know what is behind it" -> "grow it with direction
# and feel"). Correction of what I told the founder: the body's skin already feels which side is touched (front / right / behind / left,
# within .8 cells; skin 0-3, and a copy in 4-7) - I had said there was one bump bit only (that is the felt-motion channel). What it lacked
# is what the touched thing feels like. ATANOR_TOUCH_FEEL=1: skin 4-7 = closeness x feel per side (wall .3 hard, food .65 soft, water 1.0
# wet) - a feel on the skin, not a name; the sense vector's size is unchanged. Unset = as before.
# Growth G (replaces F100's growth, stopped 14 minutes in, unread): s3_worlds 9104_0 9105_1 9106_0, tag _g, ATANOR_EYE=1.1 ATANOR_FOV=100
# ATANOR_TOUCH_FEEL=1; then the seen eyes (with bearing) grown on it. Two body changes at once (field of view, touch feel) - said plainly;
# the check against s3_e is of the pair. Separate later only if the pair is worse.
## Seen eyes with bearing, grown again (A2 9104, 64 bodies, 6,000 beats, s3_e): error .58 cells over 2,740 stops; springs 91% right over
12,870 pictures; 59,028 writes into the place memory (was 28,876 without bearing). Carried to the viewer with G1 (gut). Dashboard (8777)
now shows general inner-state indices (wholeness, lack, habit, unfamiliarity, gut's share, eye's certainty, expects relief in view, journey
progress, memory change) - the being's own, not room measures.

# SM3 (registered; founder 2026-11-28 on the viewer: "it sees the water and still walks past - why?")
Seen on the viewer (one body, strong detour room, beats 1,500-1,594): water in view (its eye .69-.70), its goal a water place - and it walks
past to a corner. Two causes read off the dashboard: (1) its eye's own error rose from .6 to 3.7 cells in this room (the eye grown in A2 does
not hold here; it rightly stopped writing its map), so the place its eye had written for the water is cells away from the water; (2) what
it sees now does not steer - sight only writes a place memory, and it then walks to the remembered place. One change (with ATANOR_SEEN):
while it lacks an inside and its eye says relief of that kind is in view, the homing content points where its eye says it is now (its own
learned bearing and distance), not where memory places it. Viewer at once. To measure with the three pocket-room conditions.
Finding to keep: transfer of the seen map to a room of another shape is weak (error .6 -> 3.7) - Astra's second condition is not met yet.

# Links between organs (registered 2026-11-28; founder: "oil these connections"; atanor_os/HUMAN_DIFFERENCES.md #2, #5, #7) - three flags
P1 ATANOR_PARALLAX=1: the two eye nets get this picture, how it changed since the last beat, and the own step that changed it (motion
  parallax: depth from its own motion, the same geometry in any room). Eyes regrown in two rooms in turn (9104_0 then 9105_1, 4,000 beats
  each) instead of one. Bar: its eye's error on new stops in a room it was not grown in < 1 cell (without P1: .6 -> 3.7 in the pocket room).
R5 ATANOR_RELY=1: each source keeps how far off it has been about where relief came - the eye (its written place for the pictures that
  faced the relief) and the memory (its goal place's own position) - a fading mean in cells, updated at each relief. While it lacks, the one
  whose record is surer leads the homing content this beat (eye: its certainty now / its error squared; memory: 1 / its error squared).
  Replaces SM3's "the eye leads when it sees". First reading (64 bodies, 700 beats, A2): eye 1.4 cells off, memory 4.0 - the place units are
  coarse, as the unit-region check showed.
L7 ATANOR_OWN_LEAVE=1: a journey past its own longest paying journey of late (fading) is booked at what it cost so far and the gut is asked
  again (may choose the same place; its record now holds the failure). Replaces "three times the usual length". A first version (mean of
  paying journeys) collapsed to 4.5 beats - sips at a spring are short paying journeys - and churned 2,639 journeys in 700 beats; changed
  before any registered run.
Measure together on the pocket room's three conditions after growth G.

# LG1 claim ledger + PK3 pocket room's three conditions (registered 2026-11-28; Astra's review of R5, LOKI d637cac - read, not fetched)
Astra's review (synthetic, 24 seeds): R5 is worth keeping, but belief belongs to "this claim under this condition", not to "the eye" or
"the memory" as a whole; score only the same spring; successes alone bias the record; 1 / mean-distance^2 is not an inverse variance;
recovery of a source that became right again took a median of 14 confirmations. Advice: before changing behaviour, strengthen the ledger.
Done: R5b - the memory is scored only when its goal was for the inside that rose (it had been scored against any relief: my error; the 4.0
cells was inflated by goals for the other kind). LG1 - each written claim of the eye is frozen when written and closed as: filled there
(within 2.5 cells) / reached it lacking and nothing came for 10 beats / died after reaching / died never having reached. Read-out only;
choice is not changed by it. Smoke (64 bodies, 600 beats, condition b): 143 claims - 36 filled there, 13 tried and nothing, 94 open; the
eye's place error at fills 1.33 cells; memory (same kind, 3 scored) 2.51.
PK3 (tools/s5_space.py --test strong --cond a|b|c): a - it has eaten at that very place (first through a gap in the pocket's top; the gap
then closes: the way it knows is blocked, the first step must go away); b - the place is new, the look is known (the food first stands by
the pocket's mouth, then at the top); c - as before (found for the first time). 2,000 + 2,000 beats, 64 bodies, seed 9501, s3_e eye 1.1 with
R1, IM2, seen eyes with bearing (carried), G1, R5, L7, T1, full weight. Read-outs: food fills and deaths by phase, the ledger's four
outcomes, eye vs memory error on same-kind pairs, which led. The two numbers Astra asked for: does eye < memory hold on same-kind pairs;
how many claims could be checked at all in lives that died without a fill.

# LV1 two-lever device (registered before running; Astra's whole review, founder 2026-11-28 "build it now and show it") - tools/lever2.py
Outside space: the first gate of the intellectual axis. A body with two insides that drain (.004 a beat). Two unnamed levers; an action
lasts 16 beats. One lever brings, 8 beats later, a rise (+.30) of whichever inside is lower; the other brings, 14 beats later, a fall (-.10)
of both. Phase 1 (1,500 beats): the levers are linked - only "wait" or "both"; the rise and the fall always come as a pair and pressing
both does not keep a body alive for long. Phase 2 (to 5,000): each can be pressed alone; nothing rewards trying one alone. Phase 3 (to
9,000): the wiring is swapped, the device looks the same. A death refills the body; memory goes on.
The being is the common principle alone, not the room being: Astra's SomaticReadout (as wired for the gut in the room; cue = the device's
unchanging look) + wholeness as the only judge. Said plainly: this tests the common organ, not that the room being carries over.
Arms, 24 seeds each: gut / always both / random. Pass (Astra's scene): (1) in phase 2 it presses a lever alone without being told, finds
the cause (5 presses of the causal lever in a row) in >= 20 of 24 lives, and its phase-2 deaths are below both controls'; (2) after the
swap it drops the old lever and finds the new cause again in >= 20 of 24. Expected (said before): (1) met - an untried action is expected
to change nothing, which beats "both" whenever the fall would hurt more than the rise helps; (2) met but slowly, wrong at first (Astra's
flipped-effect result: 24/24 wrong before feedback).
## LV1 result (24 seeds; deaths by phase 1 / 2 / 3): both bars met - with the limits said below
gut: 48 / 20 / 95; tried a lever alone 24 of 24 (median 13 beats after the levers came apart); found the cause 24 of 24 (median 77 beats);
  after the swap found the new cause 23 of 24 (median 42 actions, 9 wrong presses first). Phase-2 picks: wait 48, both 649, first alone
  4,509, second alone 48.
always both: 48 / 120 / 144 (never tries alone). random: 128 / 318 / 330; found the cause 1 of 24, after the swap 5 of 24.
Bars: (1) alone-press and cause found >= 20 of 24, phase-2 deaths below both controls (20 vs 120, 318) - met. (2) re-found after the swap
>= 20 of 24 - met (23), slowly and wrong at first as expected (deaths in phase 3: 95, below both controls but 4.7x its own phase 2).
What this shows: the common principle (cue -> kept action -> later change of its own insides, judged by wholeness) separates two changes
that always came together, by its own action, outside space, and revises after a hidden change. What it does not show: (a) that the room
being carries over - this is the common organ alone, built by me for this device (the action set, the 16-beat action, the cue are given);
(b) a chosen experiment - it tries a lever alone because an untried action is expected to change nothing, not because it compares two
explanations and picks the action that tells them apart; (c) anything about efficiency on a personal device. Viewer on 8779.

# LV2 the lever device as a world of the room body; the whole room being in it, unmodified (registered before running)
Founder 2026-11-28: "make it an integrated being - do not cut organs out; it will leave unused what it does not need (nobody removes the
gut to test a liver drug)". tools/lever_world.py: the same body contract as the room (same eyes, skin, legs, neck, hand, two insides) in a
closed 3 x 3 cell with no springs; the hand's two gestures are the two levers; effects, delays and phases as LV1 (linked 1,500 beats, apart
to 5,000, swapped to 9,000). Being: s3_e with everything it has now (R1, seen eyes, IM2, G1 gut, R5, L7, T1, full weight), nothing changed
for this world. 16 bodies, seed 9601. Read-outs: presses by phase (first / second / both), the causal lever's share of single presses in the
last third of phases 2 and 3, deaths by phase, who chose (pull / value / random / held / tried), cells walked, the gut's journeys.
The lone organ (LV1) found the cause 24 / 24. Pass: causal share >= .8 in the last third of phase 2 and >= .8 again in phase 3, deaths in
phase 2 below phase 1's rate. Expected (said before): not met - its gut asks about journeys to places and its homing points at old springs;
nothing in it yet ties "this gesture, kept" to "my insides later" away from a spring. The gap to LV1 = the list of what was room-only.
Smoke (8 bodies, 450 beats): presses both 69 | first 44, second 22 | first 34, second 32; held 78% of beats; it walks 130-180 cells a phase.

# Q1 / EF1 three properties for every organ (registered 2026-11-28; founder: "how does a person leave an unneeded organ unused - metacognition,
# or each organ's own metabolism? ... put the three properties in; imitate what can be imitated") - built, not yet measured
Looked up (one search each, 2026-11-28): signalling takes most of the grey matter's energy, which favours sparse, efficient codes (Attwell &
Laughlin 2001; later budgets lower the spike's share); attention as the precision (gain) of prediction errors - an unreliable error is
turned down (Feldman & Friston 2010; contested: a 2024 critique says precision alone does not capture attention); movement as an effort -
reward trade, effort = energy spent, larger reward -> more vigour (Shadmehr, Huang & Ahmed 2016; Summerside et al. 2018; one study finds
choices follow a subjective effort that departs from the metabolic one). So: mostly not metacognition - nothing knows "this organ is not
needed"; an organ with no input is silent, a signal that keeps being wrong is turned down, and using anything costs.
Q1 ATANOR_QUIET=1 (Mind._quiet): the two organs that say where to go - the lean (toward its next place) and the homing plan - each keep
  their own record: of the beats on which the body did what the organ asked (its top gesture) and it had named a place more than .7 cells
  away, the share on which the body came nearer that place by its own path sense (> .05 cells). The organ's content is multiplied by that
  share (starts at 1 = as it was; fading; never under .05 so that it can come back). Checked every such beat, not only at relief -
  this is what the two failed trust rules lacked. With R5 (eye vs memory) this is the same principle on a third and fourth source.
EF1 ATANOR_EFFORT=e: using the body costs - a beat of walking 1, of reaching .5, of turning .3, times e times the resting drain, taken from
  both insides; standing still is free. A change to the world's body, decided by the founder ("put all three in").
Smoke (lever world, 8 bodies, 450 beats, e = .5): the lean's record fell 1.0 -> .52 in the closed cell (468 checks), the plan's stayed
(10 checks); deaths 0 / 10 / 6 (without: 0 / 2 / 4) - the effort cost bites in a world that drains fast.
To measure (after the runs now going; one at a time, as Astra's review asks): (a) A2 9104, 64 bodies, 3,000 beats, the room recipe with and
without Q1 - deaths and food wait not worse by > 10% (Q1 must not silence what works); (b) the lever world with and without Q1 - cells
walked in the closed cell (bar: at least halved) and the causal lever's share; (c) EF1 apart from Q1, e = .25 and .5, in A2 and the lever world.

## LV2 result (the whole room being, unmodified, in the lever world; 16 bodies, 9,000 beats): not met, as expected - and the gap is the list
Deaths by phase 47 / 118 / 281. Presses: linked 1,321 | first 1,973, second 1,030 | first 1,668, second 1,771. The causal lever's share in
the last third: phase 2 .668, phase 3 .533 (bar .8 both; the lone organ: 24 / 24 found it). Who chose: held 80-83% of beats, pull 7-10%,
tried 9-10%, value 0. It walked 2,930 / 5,559 / 5,701 cells inside a closed 3 x 3 cell. Its gut was asked 11,725 times - about journeys to
places. Reading: in phase 2 it leans to the causal lever (.67 - its pull, the scene memory of relief by gesture, does learn something),
but after the swap it does not re-find it (.53 = chance). What was room-only, read off the numbers: (1) the gut's unit is a journey to a
place; (2) every goal is a place; (3) the organs that say "go there" keep speaking where there is nowhere to go (Q1 was not on in this
run); (4) moving costs nothing (EF1 not on). Next: the same run with Q1 and EF1, then the gut's unit made general (an action kept, not a
place gone to).
## PK3 results so far (a, b; c running) - 64 bodies, 2,000 + 2,000 beats (deaths, food fills, median wait by phase)
a (ate at that very place, then the gap closes): 101, 94, 372 | 82, 126, 227 - it keeps eating after the known way is blocked (leaves the
  pocket in 113 beats, was 41). b (the place is new, the look is known: food by the pocket's mouth, then at the top): 50, 212, 127 | 108, 59,
  362 - at the new place fills fall to 28% and deaths double; the look alone does not carry it there in time.
Ledger (Astra's two numbers): on same-kind pairs the eye's place error is .81-.82 cells, the memory's 6.4-7.0 (400-470 scored): the gap
holds and is larger. Claims 791 / 985: filled there 265 / 463, tried and nothing 97 / 154, died after reaching 144 / 139, died never having
reached 191 / 143 - a fifth to a quarter of claims could never be checked. The gut's journeys end after ~9-11 beats (12,464 in 4,000 beats):
L7's "longest paying journey of late" is still dragged down by sips at a spring - my measure, wrong again; to fix before reading the gut.

## PK3 c (found for the first time): 128 deaths, 0 food fills | 163, 66, wait 299 - nothing in the first 2,000 beats
The three conditions in order: a (ate there; way then blocked) keeps eating 94 -> 126; b (look known, place new) falls 212 -> 59;
c (first finding) 0 -> 66. As Astra ordered them. Eye vs memory on same-kind pairs in c: .76 vs 8.59 cells. The carried eye knows the look
of food in c too - and still nothing was found in the first half: the look alone does not find a far spring in time.
# Q1b / L7b (changed before any registered run of Q1 / L7; my measures were off)
Q1b: an organ's "nearer" is scored only on beats where the gesture done is, by its own forecaster, a move - a turn it asked for is not a
failed approach (first smoke: its record was ~.5 in a room where it lives and in a closed cell alike). L7b: only journeys that began more
than 8 beats after its last relief count toward its usual journey length (a sip right after a sip is the same meal; its usual length had
sunk to 9-11 beats and journeys were cut 12,000 times in 4,000 beats).
Runs (one start each, the registered checks): A2 9104, 64 bodies, 3,000 beats, the newest recipe with and without Q1 (bar: deaths and food
wait not worse by > 10%); the lever world, 16 bodies, with Q1, and with Q1 + EF1 (.25) - against LV2's .668 / .533 and cells walked.

# EFF1 the efficiency ledger's first line (tools/cost_cpu.py; Astra's four columns) - desktop CPU stand-in, NOT the laptop; power not measured
One body of s3_e with everything on (R1, seen eyes, IM2, G1, R5, L7, Q1, T1), no graphics card, 4 threads, 200 beats after 60 warm-up:
| part | mean ms | p95 ms | p99 ms |
|---|---|---|---|
| world (physics + drawing; not the being's cost on a real device) | 6.4 | 8.2 | 8.6 |
| senses (eye, skin, path) | 8.0 | 9.5 | 10.8 |
| choice | 7.1 | 13.0 | 14.2 |
| learning after the beat | 112.7 | 5.2 | 7,045 |
| the being's beat (senses + choice + learning) | 127.8 | 26.0 | 7,059 |
Beats over 100 ms: 1.5%. Process memory 1.9 GB (Python + the framework; the being's own files are 3 MB: going 1.6, mind 1.3).
Reading: an ordinary beat costs the being ~20 ms on this CPU (the 2026-11-27 GPU figure of 39 ms was dominated by per-call overhead, not
work) - inside the 100 ms bound here. What breaks the bound is rare and huge: a learning burst of ~7 s every so often (the skill / value
learning done in the waking loop) - 1.5% of beats, 88% of the mean. That belongs to rest or sleep, not to a waking beat ("no pause over
200 ms" was set 2026-11-26 and is not met). Memory: 1.9 GB resident is the framework's, far over what glasses with 2 GB in all can give.
Not measured: the laptop itself, watts, joules, direct experiences needed. Columns 1 and 2 of Astra's ledger stay empty until the laptop run.

# Astra leads the roadmap (founder 2026-11-28). Astra's order, fixed: finish Q1 / EF1; in the lever world read "the hand actually used ->
# the delayed change of its insides" outside choice; re-read pocket room b as a first-encounter chain; take the one 7-second call out of the
# waking loop. No new organ before these three are in. (Astra's 714123a, read not fetched: with the walking organ left in, three changes
# together recover 24 / 24 in its synthetic body - record the movement actually kept, correct the walking organ's promise by the real change
# of the insides, judge by the lack at the time the outcome arrives; a cost of walking was not needed.)
## RL1 the 7-second call found and moved (tools/cost_cpu.py with a profile; registered as engineering, apart from the research line)
The call: Mind.after, every 50 beats, 20 gradient steps of 2,048 samples on its forecaster (core.loss) - ~2.8 s a burst on this CPU.
ATANOR_REST_LEARN=1: awake it only counts the burst as owed; Mind.rest() does the owed steps (at most 400 a rest, the rest counted as lost,
not hidden); the tools call it where they already paused for the going skill (every 1,000 beats). Same body, same flags, 200 beats:
the being's beat mean 16.7 ms, p95 21.8, p99 23.2, beats over 100 ms 0% (before: mean 127.8, p99 7,059, 1.5%). The cost did not go away,
it moved: the rest took 20.8 s for 3.3 s of waking compute - the forecaster's learning is ~86% of all the being computes. Not yet measured
(Astra's second judgment): does learning later cost lives right after a change (lever world's swap) - RL1 on / off, same seeds.
## SH1 shadow first look (lever world, 8 bodies, 750 beats; read-only, the being unchanged): the lived record does hold it
A second gut fed the same record as "the movement actually begun -> what its insides did 1-20 beats later" (first hand / second hand / a
walk begun): summed change after the first hand vs the second, at the end of each phase - linked -.054 / -.037; apart (first is causal)
-.049 / -.083; swapped (second is causal) -.085 / -.062. The causal hand is the less bad one in both phases, within 250 beats each, from
~100 onsets a hand a phase. The being's own gut held 25 actions, all places. So, by Astra's table: the experience was there and it can be
told apart from the lived record; what is missing is a place for that knowledge among the candidates. Full run (16 bodies, 9,000 beats) next.

## Q1 check in A2 (9104, 64 bodies, 3,000 beats, one start; the newest bundle with and without Q1): the bar is met - and the bundle is the news
| | deaths | food fills | food wait (median) | circling |
|---|---|---|---|---|
| bundle without Q1 (R1, seen eyes, IM2, G1, R5, L7, T1, full weight) | 115 | 204 | 253.5 | .037 |
| bundle with Q1 | 22 | 304 | 176.5 | .044 |
Bar (Q1 must not make A2 worse by > 10%): met - deaths -81%, wait -30%. Q1's own record in this room: lean .63, plan .72 (19,448 / 906
moves scored; 28,782 asked-for turns not scored) - above the closed cell's first smoke (.52), as it should be.
But the bundle without Q1 (115 deaths) is far worse than the adopted room recipe on the same room and length (s3_e + T1 + J1: 11 / 18 / 18
by rep). Something stacked since the recipe harms A2, and Q1 hides part of it by turning the two "go there" organs down to .6-.7. One start
only. Also: the gut's usual journey is still 10 beats after L7b - that fix did not do what I said.
# F1 falsification, one out at a time (registered; Copilot / Astra: "falsify one by one, no new organ"): A2 9104, 64 bodies, 3,000 beats,
same start: the adopted recipe (reference), and the bundle with Q1 minus one - no gut / no seen eyes (and no R5) / no IM2 / no R1.
Reading: an arm that does better than the full bundle (22 deaths, wait 176.5) by >= 10% in deaths and wait names what harms; an arm that
does worse names what helps. The harmful ones go off and to "closed" unless a second start reverses it.

## Q1 and EF1 in the lever world (whole being, 16 bodies, 9,000 beats, one start): Q1 does not make it quiet there; EF1 costs lives
| arm | deaths 1 / 2 / 3 | causal share, end of phase 2 / 3 | cells walked 1 / 2 / 3 |
|---|---|---|---|
| LV2 (no Q1) | 47 / 118 / 281 | .668 / .533 | 2,930 / 5,559 / 5,701 |
| + Q1 | 48 / 126 / 240 | .692 / .618 | 2,993 / 6,252 / 7,212 |
| + Q1 + EF1 (.25) | 85 / 154 / 420 | .708 / .504 | 3,489 / 6,656 / 7,402 |
Bar (cells walked in the closed cell at least halved; causal share >= .8): not met. With Q1 it walks more, not less. Why, from Q1's own
record: the lean's record fell only to .57 (.50 with EF1), and the plan's stayed .97 on 292-355 scored moves - in a 3 x 3 cell "nearer
the place it named" is true about half the time by walking back and forth, so "nearer" does not say "useless here". Astra's point holds:
the record must be of what following the organ did to its insides, not of getting nearer. EF1 at .25: deaths up in every phase (85 / 154 /
420) and the swap not re-found (.504) - a cost of moving, with nothing yet that turns the cost into choosing less, only kills. Not adopted;
EF1 off. Q1 stays a trial flag: it helped in A2 (one start) and did not do in the lever world what it was built for.

## SH1 result (lever world, whole being unchanged, 16 bodies, 9,000 beats; read-only shadow): its own lived record tells the causal hand
The second gut, fed the same record as "the movement actually begun -> the summed change of its insides 1-20 beats later" (fading .9995):
| end of | first hand | second hand | a walk begun | onsets first / second |
|---|---|---|---|---|
| linked (1,500) | -.056 | -.054 | -.064 | 1,039 / 1,002 |
| apart, first causal: 1,750 | -.058 | -.073 | | |
| apart: 5,000 | -.016 | -.108 | -.036 | 1,809 / 1,507 |
| swapped, second causal: 5,250 | -.037 | -.108 | | |
| swapped: 6,500 (crosses) | -.090 | -.082 | | |
| swapped: 9,000 | -.129 | -.050 | -.142 | 1,670 / 1,772 |
Linked: the two hands are alike, as they should be. Apart: the causal hand is the better one within 250 beats and the gap widens. After the
swap the record crosses over 1,500 beats later (slow: this shadow fades at .9995 a beat, my setting) and ends clearly reversed. Meanwhile
the being itself: causal share .695 / .611, deaths 47 / 130 / 225, and its gut held 64 actions - every one a place.
By Astra's three questions: (1) was there experience - yes, 1,500-1,800 onsets of each hand in every phase; (2) can it be told from the
lived record - yes, by movement and delay, not by place; (3) known but not chosen - the knowledge has no seat among the candidates.
So the first interface to change, by Astra's rule, is the candidates: what the gut is asked about. One change, to be registered next:
the gut is also asked about the movements it has begun (with the delays its own record shows), beside the places.

## F1 first launch lost to my own error (2026-11-28; recorded as it happened)
The five one-out arms launched at 01:57 ran seven hours and produced nothing. Cause: my RL1 patch to tools/a2_moving_food.py (01:46) put
the rest call at loop level instead of inside the once-per-1,000-beats block, so the 2,500-step value learning ran on every beat. I had also
sent the runs' output to nowhere, so nothing showed the stall. The other tools (a2_view, a3_rooms, lever_world, s5_space) have the call in
the right place; the Q1 A2 pair and the lever-world runs were not touched by this (the A2 pair started before the patch). Fixed, a progress
line every 250 beats added, and the same five arms rerun unchanged (same judge, same start) in two batches. No result of the lost launch is used.

## F1 result: one-out falsification in A2 (64 bodies, 3,000 beats, room 9104; second start = --rep 1 for the arms that could flip)
Judge registered before the run: against the full bundle + Q1, an arm more than 10% better names what harms, a worse arm names what helps.
| arm | start 1: deaths, wait, food fills | start 2: deaths, wait, food fills |
|---|---|---|
| adopted recipe (none of the new; mismatch + learned trust) | 11, 179.0, 332 | 18, 211.5, 312 |
| full bundle + Q1 (gut, seen eye + R5, imagined way, remap, own leave) | 22, 176.5, 304 | 91, 207.0, 264 |
| without the gut | 30, 188.0, 285 | 65, 188.0, 287 |
| without the seen eye (and R5) | 17, 256.0, 280 | 73, 199.0, 198 |
| without the imagined way (IM2) | 22, 176.5, 304 | - |
| without the remap (R1) | 72, 181.0, 293 | - |
Reading, as registered:
- The full bundle is worse than the adopted recipe in both starts (deaths x2 and x5) and unstable between starts (22 -> 91); the recipe is
  stable (11, 18). The bundle is NOT adopted for A2; the recipe stays the room's main line.
- No single removal brings the bundle back to the recipe. So the harm is not one organ. The bundle also lacks two things the recipe has
  (mismatch, learned trust) - one-out could not test that; the separating run is one-in (recipe + one addition at a time).
- Remap: removing it costs most (22 -> 72, one start) - it helps inside this bundle.
- Gut: sign flips between starts (30 vs 22; 65 vs 91) - not shown to help or harm. Its journey length is still ~10-11 beats (unfixed).
- Seen eye: fewer deaths without it in both starts (-23%, -20%) but food comes later in start 1 (wait 256 vs 176.5) and fills are fewer in
  both - mixed; suspect for lives, useful for finding. Not closed, not adopted.
- IM2: the arm is identical to the full bundle to the last number - the imagined way never fires in A2. Inert here.
- Q1's "115 -> 22" (one start) stands only as "Q1 hides part of the bundle's harm"; with the second start at 91 it is not a recipe.

## F2 one-in on the adopted recipe (registered before the run, 2026-11-28; founder: "run it")
Question F1 could not separate: is the bundle worse because of something it has, or because it lacks the recipe's two (mismatch, learned
trust)? Same room and beats as F1 (9104, 64 bodies, 3,000 beats), two starts each (--rep 0, 1). Arms: recipe + remap; recipe + gut (with
own leave); recipe + seen eye (with R5); recipe + Q1; the full bundle + Q1 with the recipe's two switched on. Reference: recipe 11 / 18
deaths, wait 179 / 211.5 (F1). IM2 is left out (never fires in A2).
Judge: an addition with deaths more than 10% above the recipe in BOTH starts harms on the recipe (closed for the room); at or below the
recipe in both = harmless here (says nothing yet about helping); mixed = not shown. If the last arm returns to the recipe's range in both
starts, the bundle's harm was what it lacked. One start differing is not read.

## F2 result: one-in on the adopted recipe (deaths, wait median, food fills; start 1 / start 2; recipe = 11, 179.0, 332 / 18, 211.5, 312)
| recipe + | start 1 | start 2 | by the registered judge |
|---|---|---|---|
| remap (R1) | 26, 200.0, 285 | 21, 157.0, 311 | deaths +136%, +17%: harms on the recipe - closed for the room |
| gut + own leave (G1, L7) | 32, 161.0, 307 | 38, 332.0, 250 | deaths x2.9, x2.1: harms - closed for the room |
| seen eye + R5 (with the map it writes into) | 20, 206.0, 287 | 62, 197.0, 276 | deaths +82%, x3.4, fewer fills: harms - closed for the room |
| Q1 | 12, 142.0, 337 | 20, 134.0, 305 | deaths +9%, +11% (1 and 2 bodies): not harmful by the judge; wait -21%, -37% |
| the full bundle + Q1 with the recipe's two on | 47, 163.5, 294 | 98, 207.0, 266 | does not return: the harm is in what the bundle has, not in what it lacked |
Reading: three of the four things I stacked on 11-27/28 (remap, gut over journeys, seen eye steering) each cost lives when added alone to
the recipe, in both starts. They are switched off for the room (flags stay, default off). F1's "remap helps inside the bundle" and this
do not contradict: inside the bundle it repairs harm the others make. Q1 alone is the one addition that does not cost lives and shortens
the wait in both starts - a helping judge was not registered, so it is a candidate, not adopted; it needs its own registered run.
What this does NOT say: that the eye is useless (first-meeting cases, pocket room b, are a different question) or that these organs fail
outside this room (the gut found the cause alone in the lever device).
My error in this run: the first "recipe + seen eye" arm ran without the map the eye writes into (ATANOR_IMAGINE_MAP), so the eye never
ran and the arm equalled the recipe to the last digit; caught by that equality, rerun with the map on - the numbers above are the rerun.
The seen arm therefore adds two flags (eye + its map), not one.

## PK3b-chain: pocket room b read as a first-meeting chain (Astra's order, step 3; registered before the run, 2026-11-28)
Judge side only; nothing in the being changes (one read-out line in going.py keeps the heading beside the position it already keeps).
Same run as PK3 b (64 bodies, 2,000 + 2,000 beats, seed 9501, same flags as then = the stacked bundle, because the chain needs the eye's
claims) plus a second arm with the adopted recipe (no eye claims: only sight, approach, reach, fill can be read there).
One meeting per body: the life in progress when the food moves (t = 2,000), until its first food fill or its death. First beat of:
 1 sight (a ray of its own view hits the food; judge's cast over its view columns) - 2 claim (the eye's kept food claim, turned into the
 world, within 2 cells of the food) - 3 candidate (the homing or lean target within 2 cells of the food) - 4 approach (within 2.5 cells) -
 5 reach (within 1.2 cells) - 6 fill. Also: a candidate within 2 cells of the OLD food place, and death.
Reading (no bar; a diagnosis): the largest drop between neighbouring stages, counted over bodies, names the first break. It separates
"never saw it" / "saw, the eye did not claim" / "claimed, never a candidate" / "candidate, not approached" / "reached, not filled".
Check of my own turning into the world: for bodies that filled, the claim's distance to the food at the fill (should be near the eye's ~.8 cells).

## PK3b-chain result (64 bodies, 2,000 + 2,000 beats, one start; one meeting per body after the food moves)
| | bundle (as PK3 b) | adopted recipe |
|---|---|---|
| phases: deaths, food fills, wait median | 45, 216, 125.5 -> 75, 108, 262.0 | 43, 195, 154.0 -> 91, 85, 242.0 |
| 1 saw the food (median beat) | 56 (214) | 57 (219) |
| 4 came within 2.5 cells | 49 (442) | 49 (381) |
| 5 came within 1.2 cells | 29 (521) | 35 (382) |
| 6 filled | 31 (478) | 37 (449) |
| died before a fill | 33 | 27 |
| - of those, last stage: never saw / saw only / within 2.5 / within 1.2 | 1 / 1 (+13 with a candidate) / 8 / 10 | 7 / 8 / 2 / 10 |
| candidate at the food (bundle only; median beat) | 41 (617) | - |
| candidate at the OLD food place | 64 (beat 1) | - |
Reading:
- Seeing is not the break: 56-57 of 64 saw the new food in that life. But the first sight comes late (median ~215 beats after the move).
- The largest drop is at the END of the chain, in both arms: 49 came within 2.5 cells, 31-37 filled, and 10 bodies in each arm died having
  been within 1.2 cells of the food without ever filling. A fill in this world needs the hand gesture while the straight-ahead ray is on
  the food within reach - being beside it is not enough. So in condition b "seen and reached but not taken" is a main loss, the same in the
  recipe (no eye claims at all) - it is not the eye's claim, nor the candidate.
- The candidate comes AFTER the fill for most (median 617 vs 478): the new place became a goal by having eaten there, not by having seen
  it. All 64 held the old place as a goal from the first beat.
- The bundle and the recipe differ little in this chain (fills 31 vs 37 in the first meeting; second-half deaths 75 vs 91, one start).
Not readable - my instrument, said plainly:
- Stage 2 (the eye's claim): 3 bodies. The ledger keeps one claim per kind per body, so while the old food place's claim stays open a new
  sighting has no line; and my check (claim-to-food distance at the fill, 9.9 cells) was read after the ledger had already closed the
  claim that filled, so it checks nothing. Stage 2 needs a per-sighting record; until then "saw, the eye did not claim" and "claimed, not a
  candidate" are NOT separated.
- "Within 1.2 cells" (29) is below "filled" (31): the reach of a fill is longer than my 1.2 - stage 5 undercounts.
- Deaths are not split by which inside ran out (water is at the far side of the room).

## PK3b-chain 2 (registered before the run, 2026-11-28; founder: "fix it and measure again")
The same run, bundle arm (the chain needs the eye), with my instrument's three faults mended - nothing in the being changes:
- stage 2 is read from what the eye says each beat (its own "relief of the food kind ahead" above one half, with its distance and
  bearing), not from the one-line ledger: 2a the eye says so while the food is truly in its view; 2b that place, turned into the world,
  is within 2 cells of the food. Check of the turning: the median distance of those places from the food (should be about the eye's ~1 cell).
- the end of the chain is split: beside it while lacking food (centre within 1.9 cells) / facing it within reach while lacking (the
  straight-ahead ray on the food within the world's reach) / fill (= the hand gesture then).
- deaths before a fill are split by which inside was lower at death.
Also counted: beats the eye says "food ahead" with no food in view (false claims), per body.
Reading as before: the largest drop between neighbouring stages names the first break; now "saw, the eye did not say" / "said, wrong
place" / "right place, not a candidate" / "beside, never facing" / "facing, no hand" are separated. One start; a diagnosis, no bar.

## PK3b-chain 2 result (bundle arm, 64 bodies, one start; phases 45, 216, 125.5 -> 94, 80, 277.5)
Check of my turning into the world: the eye's said place is a median 1.37 cells from the food - valid this time. False "food ahead" on 4.7% of beats.
| stage (first beat in that life) | bodies | median beat | of the 33 that died before a fill, ever reached it |
|---|---|---|---|
| 1 saw the food | 55 | 234 | 24 |
| 2a the eye says "food ahead" while it is in view | 48 | 310 | 19 |
| 2b at the right place (within 2 cells) | 46 | 380 | 18 |
| 3 a candidate there (homing or lean target) | 23 | 500 | 15 |
| 4 within 2.5 cells | 49 | 425 | 18 |
| 5a beside it while lacking food (centre within 1.9) | 40 | 494 | 13 |
| 5b facing it within reach while lacking | 12 seen (see note) | 478 | 0 |
| 6 fill | 31 | 485 | - |
Deaths before a fill: 33, of which 32 with food the lower inside. All 64 held the old food place as a candidate (median beat 5).
Reading:
- The eye is not the break: of 55 that saw it, 48 were told by their eye and 46 at the right place.
- Break A, knowing -> goal: only 23 of the 46 ever had the new place as a candidate, and 23 of the 31 fills came WITHOUT it having been a
  candidate first. What the eye knows mostly does not become what the being goes for; the old place stays the goal.
- Break B, beside -> facing: 13 bodies died lacking food having stood beside it, and not one of them ever had it straight ahead within
  reach; no body that did face it within reach while lacking died unfilled. Being near is reached; turning to it is not.
- 9 died without ever seeing it (late first sight, median 234 beats).
- So the 33 deaths end at: never saw 9 / saw, eye silent or wrong 6 / right place but never beside 5 / beside, never facing 13.
Faults that remain, said plainly: stage 5b is read after the world's step, so a body that faces and fills in the same beat is not counted
as facing (19 fills "without facing") - 5b's count is a floor, its "0 died" stands. This run's second half differs from the first chain
run with the same flags and seed (deaths 94 vs 75): the runs are not repeatable to the body on this GPU; one start, a diagnosis.

## RL1b: does learning the forecaster later cost lives after the wiring is swapped? (Astra's second judgment; registered before the run, 2026-11-28)
The lever world, the whole being unmodified, 16 bodies, 9,000 beats (linked 1,500 / apart to 5,000 / swapped to 9,000), two starts
(seeds 9601, 9602). Arms: forecaster learning inside the waking loop (as before) vs moved to the rest once per 1,000 beats
(ATANOR_REST_LEARN=1). Everything else the same.
Judge: RL1 costs lives if the deaths after the swap (phase 3) are more than 10% higher with the rest arm in BOTH starts; not shown if
they differ in sign or by less; also read: causal share at the end of phases 2 and 3, and the forecaster steps lost over the rest's cap.
Known limit said before: these runs are not repeatable to the body on this GPU, and the being hardly uses the forecaster for choosing in
this world (held 80%+), so a null result says "no cost here", not "no cost".

## RL1b result (lever world, whole being, 16 bodies, 9,000 beats; deaths by phase linked / apart / swapped; causal share at the end of phases 2, 3)
| arm | start 9601 | start 9602 |
|---|---|---|
| forecaster learning inside waking (as before) | 45 / 114 / 546; .742, .333 | 45 / 127 / 473; .734, .390 |
| moved to the rest (RL1) | 48 / 177 / 347; .651, .474 | 45 / 147 / 292; .685, .486 |
By the registered judge: RL1 does NOT cost lives after the swap - deaths after the swap are lower with it in both starts (-36%, -38%).
What the judge did not ask and the numbers show: before the swap the rest arm is worse (deaths apart +55%, +16%; causal share .65-.69
against .73-.74). So the likeliest reading is not "later learning is better" but "it learned the first wiring less firmly, so it lost
less when the wiring turned": after the swap the waking arm falls BELOW chance (.33, .39 - it keeps pressing the old cause), the rest arm
sits at chance (.47, .49). Neither arm finds the new cause. This is the same seat problem as SH1, not a learning-time problem.
Weakness said plainly: the waking arm at seed 9601 gave 281 (LV2) and 225 (SH1's life) deaths after the swap in earlier runs and 546
here - the spread between runs of the same seed is as large as the effect read here. Two starts agreeing inside one batch is weak
evidence. The forecaster steps lost over the rest's cap were not written to the result (my omission).
Decision: RL1 stays a trial flag (default off). The 7-second stall is gone with it and no cost after the swap is shown; the cost before
the swap is unjudged and needs its own registered run before RL1 is adopted.

## DR1 body-driving tests (registered before the run, 2026-11-28; founder: "is it not intelligent, or can it not drive its body? run both,
## apply nothing until Astra has answered")
Judge side only (tools/drive_test.py); nothing is added to the being. Open 16 x 16 room, food in the middle. A trial = a birth 2.5 cells
from the food, lacking food, the food at a set bearing from where it faces (0, 45, 90, 135, 180 degrees, both sides); ends at the first
food fill or after 120 beats. 64 bodies x 12 rounds = 768 trials an arm. The being is the adopted recipe (s3_e).
Test 1, does it know its body: its own forecaster's felt motion for the gesture it made against what the body then felt (forward, side,
turn), and over all 90 gestures whether the foreseen turn / step has the right sign.
  Read as "knows its body" if the sign is right for >= 90% of turning and of stepping gestures and the mean error is under a quarter of a
  gesture (forward < .10 cells of a .40 step; turn < .13 rad of a .52 turn).
Test 2, can it drive: arms own (as it is) / told (the judge's true direction to the food as its homing content at full weight - the G2L
rung, never a pass) / script (the judge's hand on the same body: turn until aimed, step until in reach, hand - the body's best).
  Read: "drives" if told fills >= 90% of trials and its median beats are within 2x the script's. told poor -> the body is not driven even
  when the direction is given (driving). told good, own poor -> it drives when told; what fails is its own knowledge becoming the goal
  (the seat). own good -> neither is the problem in this plain case.
Said before: the food's look is known to this being from its old room; the room here is new; the being keeps learning during the trials
(later rounds may be better - read first and last thirds apart if they differ).

## PK3b-chain 3 (Astra's hand-over with LOKI 2cef2a5, priority 2; registered before the run, 2026-11-28)
The same pocket-room b run (bundle arm, as chain 2), with the state read BEFORE the world's step - at the moment the world judges a fill -
for every beat a body is beside the food (centre within 1.9 cells) and lacking: the food's bearing from where it faces, its distance, and
the gesture it actually makes (hand / turn, and whether toward the food / step). For the bodies that died having been beside it, and
for those that filled. Counterfactuals on the same states, judge side, nothing stepped: a fill needs the hand AND the straight-ahead ray
on the food within reach - so "only the direction right" = it used the hand and the food would be in reach if it faced it; "only the
hand" = it was facing it in reach (hand given); "both". Counted as beats and as bodies with at least one such beat.
Reading: if the died-beside bodies mostly used the hand while not facing -> the turn is missing; if they faced in reach and did not use
the hand -> the hand; if neither would have filled -> they were not truly in reach (my 1.9-cell stage is too loose). One start, a diagnosis.

## DR1 result (768 trials an arm; birth 2.5 cells from the food, lacking food, cap 120 beats; one start)
Test 1 - it knows its body: its forecast of its own gesture against what the body felt: mean error forward .031 cells (bar < .10),
side .030, turn .022 rad (bar < .13); a turn gesture is foreseen as .45 rad against .52 felt; the sign is right for 100% of turning and
99% of stepping gestures (bar 90%). By the registered reading: it knows its body.
Test 2 - it does not drive it:
| arm | filled | median beats to the fill | by bearing 0 / 45 / 90 / 135 / 180: filled | filled by third of the test |
|---|---|---|---|---|
| script (the judge's hand) | 85.7% | 7 | 16% / 90% / 100% / 95% / 100% | .89 / .84 / .84 |
| own (the being as it is) | 14.7% | 38 | 27% / 17% / 14% / 10% / 9% | .11 / .13 / .20 |
| told (true direction as its homing content, full weight) | 47.9% | 46 | 54% / 52% / 43% / 46% / 47% | .29 / .50 / .65 |
By the registered reading: told is far under 90% and 6.6x the script's beats -> the body is not driven even when the direction is given
(driving); and own is a third of told -> its own knowledge also does not become the goal (the seat). Both, not one.
What the trials show of how: per trial (own) 31-44 beats with the hand while the food is not straight ahead in reach, 14-24 beats still,
turns toward the food 6-7 against 5 away (57% toward; told: 67%). With the food straight ahead at 2.5 cells (bearing 0: two steps and
the hand) it fills in 27% of trials alone and 54% told. So it has each piece (it foresees its gestures; it uses the hand) and does not
put turn -> step -> hand in order.
It gets better inside the test, most when told (.29 -> .65 by thirds; own .11 -> .20): practice at this teaches it - a point for a
body-practice period, to be decided after Astra (founder: "apply nothing before Astra has answered").
My instrument's fault: the script is not the body's best - at bearing 0 it fills 16% (it counts "aimed" within 15 degrees, steps up, and
the straight ray then misses the food cell's corner; a turn is 30 degrees so it cannot correct) - so "85.7%, 7 beats" understates what
the body can do, which makes the being's gap larger, not smaller. One start. The room is new to the being; the food's look is known.

## PK3b-chain 3 result (bundle arm; phases 45, 216, 125.5 -> 75, 108, 262.0; chain: saw 56, eye right place 49, beside lacking 40, fill 31, died 33)
The state before the world's step, on every beat a body is beside the food (centre within 1.9 cells) and lacking:
| | died having been beside (15 bodies, 404 beats) | filled (25 bodies, 294 beats) |
|---|---|---|
| beats beside per body, median | 19 | 5 |
| mean distance to the food's centre | 1.24 cells | 1.18 |
| mean bearing of the food from where it faces | 128 degrees | 81 degrees |
| food within 15 degrees of straight ahead | 1.0% of beats | 8.5% |
| facing it within reach | 1.2% | 13.3% |
| in reach if it faced it | 83.7% | 78.2% |
| uses the hand | 32.7% | 46.6% |
| turns (of those, toward the food) | 8.4% (44%) | 9.5% (71%) |
| steps | 65.8% | 85.0% |
| fills: as lived / if only the direction were right / if only the hand were used / both | 2 / 115 / 5 / 338 | 11 / 109 / 39 / 230 |
| bodies with at least one such beat: direction only / hand only / both | 12 / 3 / 14 of 15 | 21 / 12 / 21 of 25 |
By the registered reading: the TURN is what is missing, not the hand. The bodies that died stood 1.2 cells from the food with it at their
side or behind them (128 degrees on average; straight ahead on 1% of beats), used the hand on a third of those beats, turned on 8% and
then as often away as toward. With only the direction right, 12 of the 15 would have had a filling beat; with only the hand, 3. In reach
if faced on 84% of the beats, so my 1.9-cell stage was not too loose.
Together with DR1 (same day): it foresees what a turn does to its body, and it does not turn to what it wants. The founder's earlier
sight on the viewer ("its back against the water and it does not know") is this, counted.
Small unexplained: 2 beats of the died bodies were facing in reach with the hand and did not end the meeting (a fill in the same beat as
a death, or the spring's stock empty) - not chased.

## MC1: Astra's movement candidate in the lever world at full length, with a shuffled time-pair control (registered before the run, 2026-11-28)
Source: Astra's hand-over (her repo at 2cef2a5, MOTOR_INTERFACE_RESULTS.md; fetched with the founder's approval). Her result at 8 bodies,
1,200 beats, seeds 9781 / 9782: asking "after I began this gesture before, what did my insides do 1-20 beats later?" as a candidate at the
re-choice beat lifts the causal lever's share from .42-.58 to .92-.99 and deaths 63 -> 10. Her two asks of us: (1) the life-boundary fix
in every arm, re-verify at 16 bodies, 9,000 beats, and see whether the gain vanishes when action and outcome are no longer paired in
time; (2) the pocket-room contact read (done: PK3b-chain 3).
The bug she found in tools/lever_world.py (mine): at a rebirth the dead flags were cleared before they were used to clear the device, so a
reborn body kept the dead body's busy count and its scheduled rise / fall. Fixed here for every arm (--cut 1, the default from now on;
--cut 0 keeps the old harness). All earlier lever-world numbers (LV2, SH1's life, RL1b) carry this bug.
What is added to the being: one hook in Mind.choose (a callable `motor_candidate`, None by default - with None the code path is the old
one; the room's defaults do not change). The organ itself is Astra's class, imported from her checkout at run time, not copied here.
Arms (whole being unmodified otherwise, s3_e, eye 1.1, ATANOR_LEARNED_TRUST=0 ATANOR_TURN_ONCE=1 as RL1b; 16 bodies; linked 1,500 / apart
to 5,000 / swapped to 9,000; seeds 9601, 9602; all six in one batch):
  native   - the fix only, no hook
  choice   - the hook on, the organ fed each beat's change of the two lacks
  shuffle  - the hook on, but the change the organ is fed is the same body's change from a random earlier beat (21-255 beats back, outside
             its 20-beat window): the same numbers, no longer paired in time with what it did
Judge (Astra's, kept): the gain is re-verified if in BOTH starts the causal share at the end of phase 2 AND of phase 3 is higher with
choice than native, and total deaths are not higher. The gain rests on the time pairing if in both starts and both phases the shuffle
arm's share is nearer native's than choice's (shuffle - native < half of choice - native). If shuffle keeps the gain, the gain is not from
what followed the gesture (it may be from breaking the held gesture) and I say so.
Also read, not judged: how often the candidate replaced the pick; who chose; native-with-fix against RL1b's waking arm (45/114/546,
45/127/473) as a look at what the bug did. Known limit said before: runs are not repeatable to the body on this GPU (same seed gave 281,
225, 546 deaths after the swap), two starts in one batch is weak; the 20-beat window is the designer's; 16 bodies share one statistic, so
this is not one body learning from its own rare meetings. Nothing is switched on in the room on this result.

## MC1 result (lever world, whole being, 16 bodies, 9,000 beats; deaths linked / apart / swapped; causal share at the end of phases 2, 3)
| arm | start 9601 | start 9602 |
|---|---|---|
| native (life-boundary fix only) | 46 / 102 / 504; .796, .256 | 47 / 118 / 430; .733, .343 |
| choice (Astra's movement candidate at the re-choice) | 38 / 7 / 6; .939, .945 | 48 / 15 / 8; .939, .946 |
| shuffle (same, fed the body's change from 21-255 beats back) | 61 / 339 / 180; .532, .819 | 48 / 168 / 293; .668, .319 |
The candidate replaced the pick at 99.1% of re-choices in both choice runs (52,323 / 52,800; 48,918 / 49,373), 98.3-98.7% with shuffle.
Judge 1 (re-verified?): MET. In both starts the causal share is higher with choice at the end of phase 2 (.94 vs .80, .73) and of phase 3
(.95 vs .26, .34), and total deaths fall 652 -> 51 and 595 -> 71. After the swap the native being falls below chance (it keeps the old
lever); with the candidate it holds .95 and 6-8 deaths in 4,000 beats. Astra's short result stands at full length.
Judge 2 (does the gain rest on the time pairing?): NOT MET as registered - three cells of four. Shuffle is at or below native in phase 2
of both starts (.53, .67) and in phase 3 of start 9602 (.32), but in phase 3 of start 9601 it reads .819, nearer choice than native. The
lives do not follow: 180 deaths after the swap there against 6 with choice, and shuffle has MORE deaths than native while apart in both
starts (339, 168 against 102, 118). So: with the pairing broken the gain in lives is gone in every cell, and the gain in the share is gone
in three of four. I do not call the fourth noise. A fault in my control that would give it: I shuffled inside one body over 21-255 beats;
a body that keeps one lever for hundreds of beats still feeds the organ changes that came from that lever, so the slow pairing is left
and only the fine timing is broken (a guess, not measured). A cleaner control is the change of ANOTHER body at the same beat (MC1b below).
What the bug did (read only): native with the fix (504, 430 deaths after the swap) is inside the spread of RL1b's waking arm without it
(546, 473) - no visible effect of the bug on our earlier lever numbers at this resolution.
My errors in this run: I launched all six at once; three died at start with CUDA out of memory, the lever viewer died with them, and when
the second three started the machine became unusable and the founder rebooted it. So the batch condition I registered ("all six in one
batch") is broken: choice x2 and native 9602 ran together (beside three dying neighbours, ~1,090 s each); native 9601 and both shuffle
runs ran one at a time after the reboot (~670 s each). Arms were therefore not run under the same load. Rule from now: at most three GPU
runs at once, viewers counted, memory read first.
Limits as registered: 16 bodies share one statistic; the 20-beat window is the designer's; this world pairs a gesture and its outcome
closely; nothing is switched on in the room.

## MC1b: the cleaner broken-pairing control (registered before the run, 2026-11-28)
Same as MC1's shuffle arm but the change the organ is fed each beat is ANOTHER body's change at the same beat (the 16 bodies rolled by a
random shift 1..15 drawn each beat): the same numbers at the same time in the life of the world, paired with a gesture that did not cause
them. Seeds 9601, 9602, one run at a time. Judge: the pairing carries the gain if in both starts and both phases the share is nearer
native's than choice's (MC1's numbers above: below .868 / .601 for 9601, below .836 / .645 for 9602) and deaths after the swap are not
below half of native's. Otherwise the gain does not need the gesture-outcome pairing and I say so. Limit said before: bodies die and are
reborn at different beats, so another body's change can fall across its death; such beats are fed as they are.

## MC1b result (the organ fed another body's change at the same beat; 16 bodies, 9,000 beats, one run at a time)
| start | deaths linked / apart / swapped | causal share end of phase 2, 3 | replaced |
|---|---|---|---|
| 9601 | 45 / 129 / 95 | .861, .821 | 57,802 / 58,436 |
| 9602 | 49 / 29 / 49 | .841, .839 | 60,318 / 60,660 |
By the registered judge: the pairing does NOT carry the gain in this control. Three cells of four are nearer choice than native (bars
.868 / .601 and .836 / .645; only 9601 phase 2 is under its bar, by .007), and deaths after the swap (95, 49) are far under half of
native's (252, 215). Fed changes that its own gesture did not cause, the being still presses the causal lever .82-.86 and after the swap
dies a fifth to a tenth as often as native. It is not as good as the true pairing (.94 / .95; 6-8 deaths after the swap; 7-15 apart).
What I registered I would say, said: on this control most of the gain does not need a body's own gesture-outcome pairing.
Why this control may not have broken the pairing either (a guess, not measured): the 16 bodies write into ONE shared statistic and so
act alike. When most bodies press one lever, another body's change at that beat is mostly the outcome of that same lever. The pairing
survives at the level of the crowd. MC1's within-body shuffle has the same shape of hole in time (one start, .82). Both of my controls
moved the outcome to a place where the gesture was still the same. Neither says the organ learns nothing from pairing; neither shows it
does. The other reading stays open: at 98-99% of re-choices the pick is replaced, and replacing the held gesture by anything may itself
help (pull chose 20-30 thousand beats in every hook arm against 3-4 thousand native).
MC1c below separates these. It is the third control on one question; I say so, and it is the last - whatever it gives is the answer
handed to Astra, together with the two above.

## MC1c: the organ told a gesture it did not make (registered before the run, 2026-11-28)
Same as choice, but the gesture recorded into the organ each beat is drawn at random from all 90 (per body, per beat) instead of the one
executed; the change of the two lacks is the body's own and true; the set of gestures it may propose is still only those really executed.
No slow or crowd pairing can survive: what is credited has nothing to do with what was done. The hook still replaces picks. Seeds 9601,
9602, one run at a time.
Readings fixed now: (a) share near chance or native's and deaths near or above native's in both starts -> the gain of choice comes from
the gesture-outcome record, and MC1 / MC1b were leaky controls; (b) share and deaths stay near MC1b's (.82-.86; under half of native's
deaths after the swap) -> the gain is mostly from replacing the held gesture, not from what the organ knows, and Astra's result must be
re-read; (c) between or split by start -> said as it is, no verdict. Also written: how often the pick was replaced.

## RF1: the world's render fix on the adopted main line (registered before the run, 2026-11-28; founder on the viewer: "the old error where
## the background shows through at the food still seems to be there")
It is: World fix 2 (11-27, ATANOR_RENDER_FIX=1: the wall behind a 1-cell-high spring is drawn instead of open sky) was left "default off
until a check that the main line is not worse", and I never ran that check. So every room number since (the adopted recipe, F1, F2, the
pocket-room chains, DR1) was measured in a world that draws sky above every spring, and the viewer I restarted after the reboot showed it
too. My open item, left open. The viewer has the fix on from now (said in its label).
Run: A2 room 9104, s3_e, eye 1.1, 64 bodies, 3,000 beats, the adopted recipe (MISMATCH, LEARNED_TRUST=1, TURN_ONCE), with and without
the fix, two starts (--rep 0, 1), both arms of a start run together. Judge: the fix becomes the room's default if deaths with it are not
higher than without in both starts (the same bar as world fix 1); if higher in both, it stays off and the reason is looked for; split ->
said, a third start decides. Also read: fills, wait, and the eye's own correctness (sr_hit).
Known before: s3_e grew up seeing the faulty picture, so the fix shows it a world it has not seen (the look of a spring's surround
changes); a worse result may be that, not the fix being wrong. That is a reason to regrow, not to keep a wrong world.

# AUDIT 2026-11-28 (founder: "small errors, things fixed before and not applied - debug it all once, and update the repo")
Two read-only reviews (one of every flag against the protocol's last decision, one of the measuring tools' life boundaries and timing),
then my own reading of each finding's code. Listed whole; what is fixed, what is registered, what stays open.

## A. Corrections that existed and were not applied (the founder's case)
1. World fix 2 (ATANOR_RENDER_FIX; sky above a spring instead of the wall behind): check never run since 11-27 -> RF1 (registered above), running.
2. M1d (11-27): the place units' own positions are not part of the saved being, so a lone body (the viewer) starts every life with none
   and its homing walks it home. The carry (ATANOR_PLACE_FROM) was built, the registered one-body measure has no result, and the carry is
   silently ignored when ATANOR_LEARNED_TRUST=0. Open - no result exists; to run after the checks below.
3. P2b (ATANOR_PITCH_RETURN, corrects P2's head drifting to the floor): never measured; P2 itself has no result. Both stay trial flags.
4. tools/a2_moving_food --view still uses the wrong renderer admitted on 11-25; the food-in-view shares written then were never
   re-measured. Those shares are withdrawn as numbers until re-measured with the being's own picture.
5. The recipe is not the default: ATANOR_TURN_ONCE, ATANOR_MISMATCH and eye 1.1 are off / 1.6 unless a run sets them, and the protocol
   says both "the eye stays 1.6 on the main line" (older) and "recipe = eye 1.1" (newer). Settled here: the room's main line is eye 1.1
   with the two flags; every run of mine since the recipe passed them explicitly (checked in the launch scripts). Defaults stay as they
   are so old results reproduce; a tool now prints the recipe state at start (below).

## B. Faults in the measuring tools (read end to end; not executed unless said)
6. After ANY death every tool did `B.felt[:] = 0; x = O(B.raw())` for ALL bodies: the living bodies' organs ran a second time in that beat
   (the eye moves again, the normalisers update twice) and their felt own-motion read zero in the x carried to the next beat. Rare in a
   recipe run (11-18 deaths in 3,000 beats), every few beats in a lever-world native run (500 deaths in 4,000 beats, 16 bodies). In every
   room number so far. Fix: keep the living bodies' x, splice in only the reborn rows (the second organ call itself remains - the organs
   cannot be run for part of a batch; said). Registered as HC1 below, since it changes what the being is given.
7. tools/drive_test.py (DR1): the judge put each body down at a random spot and heading and zeroed its path organ, so the same place
   unit meant a different spot of the room every round. The "own" arm (15%) therefore mixed "does not drive its body" with "its map was
   scrambled by me". The "told" arm (48%) and the forecast test do not use the map, and the pocket-room read (chain 3: no turn beside the
   food) was in a proper frame. DR1's own-arm number is withdrawn until re-run (DR1b below). Fixed (--frame 1, default).
8. tools/s5_space.py: a body standing where the wall appears was put back at the birth point without telling its organs (its path sense
   kept the old spot for that life). Touches conditions a and c of the pocket room at the moment the wall appears, not b. Fixed (a cut).
9. tools/lever_world.py: the shadow read missed the first onset of a new life. Fixed (judge-side).
10. tools/l1_life.py: the life counter sat inside a comment and never ran, so journeys across a death were read as one life in D25's
    pieces. Fixed; L1's D25 reads are suspect.
11. tools/a3_rooms.py: bumped_held / bumped_free read a field nothing writes; always 0. Not fixed (which touch signal is meant is not
    clear from the code); those two result fields are void.
12. tools/s4_kin.py main: crashes with a division by zero at the end with the default --carry 0. To fix after RF1 (file in use).
13. rebirth() does not reset the head's pitch (only with ATANOR_PITCH); the eye's relief trace reads the refill at rebirth as relief
    (only with ATANOR_ATTEND). Both off in the recipe. To fix after RF1.
14. Flags that do nothing alone: SEEN, RELY, PARALLAX need IMAGINE_MAP (this bit me in F2); OWN_LEAVE needs GUT; PITCH_RETURN needs
    PITCH; IMAGINE_GOAL needs IMAGINE_MAP; TRUST_FROM / PLACE_FROM / TRUST_MODE need INNATE_HOMING and LEARNED_TRUST; REST_LEARN needs a
    tool that calls the rest (s4_kin, drive_test, l1_life do not). To do after RF1: being() refuses to start on such a combination.
15. Plausible, not confirmed: the learned trust's traces are not cleared at death (a relief within ~30 beats of rebirth credits the dead
    body's choices); the novelty spread takes the death-to-rebirth jump. Open.

## C. Known-wrong or unfinished readings still standing in this file
RL1's cost before the swap (unjudged); L7 journey length (unfixed; the gut was closed with it broken); TC1's crashed rerun, the A3 hops
diagnostic, W1 wall pattern (registered, no result - closed here as never run); the lever-world life-boundary bug is in LV2, SH1, RL1b and
the Q1 / EF1 lever runs (only a look, no rerun); same-seed runs are not repeatable on this GPU (affects every one-start reading); MC1's
arms ran under unequal load; the DR1 script arm is not the body's best. Flags with no entry here by name: RELIEF_SPOT (SF1), OWN_RATE
(SF3), GUT (G1), HOPS.
Nothing closed for the room is switched on by any tool (checked).

## HC1: the rebirth re-read fixed for the living (registered before the run, 2026-11-28)
Change: after a rebirth, x = where(reborn, x_new, x_before) in tools/a2_moving_food.py, a2_view.py, a3_rooms.py, s5_space.py,
lever_world.py, s4_kin.py (one helper). Default on; ATANOR_OLD_REREAD=1 keeps the old re-read. A correction to the harness.
Run: A2 room 9104, recipe, 64 bodies, 3,000 beats, old vs new re-read, two starts, with the render fix as RF1 decides. Judge: none for
adoption - the new re-read is right by construction and becomes the default either way; the run says how much the old one moved the
numbers (deaths, fills, wait). If deaths with the correction are higher in both starts, the main line's numbers are restated at the new
values and that is said to Astra.
## DR1b: the body-driving "own" and "told" arms in a fixed frame (registered before the run)
tools/drive_test.py with --frame 1, same seeds and sizes as DR1 (768 trials an arm). Read against DR1: own 14.7%, told 47.9%. No judge;
it replaces DR1's own-arm number.

## MC1c result (the organ told a random gesture instead of the one made; the change of the lacks true; 16 bodies, 9,000 beats, one at a time)
| start | deaths linked / apart / swapped | causal share end of phase 2, 3 | replaced |
|---|---|---|---|
| 9601 | 54 / 233 / 252 | .314, .691 | 56,043 / 57,073 |
| 9602 | 48 / 397 / 271 | .178, .619 | 43,258 / 44,796 |
Beside it: native 102 / 504 and 118 / 430 deaths (apart / swapped), share .80 / .26 and .73 / .34; choice 7 / 6 and 15 / 8, .94 / .95.
By the readings fixed before the run: (c), between - not cleanly (a), because after the swap its deaths are half to two thirds of
native's and its share is above native's; not (b), nothing near .82-.86.
What the numbers say without stretching: with the gesture record destroyed the being does not find the cause. While apart it presses the
causal lever LESS than chance (.31, .18) and dies two to three times as often as native. After the swap the share rises to .62-.69 - the
mirror of the same lean (1 - .31 = .69): it keeps one lever whatever it causes, and the swap happens to make that lever the good one.
That is also why it beats native after the swap: native holds the lever it learned, this one holds a lever it did not learn.
So, the three controls together, as I hand them to Astra:
 - true record (choice): .94 / .95, deaths 7-15 / 6-8;
 - record with no relation to the gesture (MC1c): cause not found, worse than native while apart -> replacing the held gesture alone
   does not give the gain; it costs lives;
 - record moved within the body's own recent past (MC1) or to another body at the same beat (MC1b): much or most of the gain stays ->
   those two did not break the pairing (bodies that share one statistic act alike; a body keeps a lever for long), as guessed.
The gain of Astra's candidate rests on the record of what followed the gesture. What is NOT shown by any of this: that a single body
learns it from its own life (16 bodies share one statistic, and MC1b shows the crowd's record is enough), and that the pairing has to be
fine in time (MC1: a 21-255 beat smear kept the gain in one start of two).
Forking said plainly: three controls on one question, the second and third registered after seeing the one before. Each registration and
its readings were fixed before its run and are in this file in order.

## RF1 result (A2 room 9104, recipe, 64 bodies, 3,000 beats; deaths; water / food fills)
| start | render fix off | render fix on |
|---|---|---|
| rep 0 | 11; 797 / 622 | 30; 657 / 556 |
| rep 1 | 18; 785 / 552 | 19; 667 / 619 |
By the registered judge: deaths with the fix are higher in both starts (by 19 and by 1), so the fix does NOT become the room's default on
this being, and the reason is to be looked for. The reason I said before the run stands as the first candidate and is not measured:
s3_e grew up in the world that draws sky above every spring, so the corrected world shows it springs it has not seen (water fills fall
16% in both starts). The second start's difference (19 against 18) is nothing; the judge's letter is met only by one death there.
What this leaves, said plainly: the being on the main line is fitted to a world drawn wrongly, and every room number is from that world.
Keeping the wrong world because the being is used to it is not a fix. The correction that follows is a being grown in the corrected
world (the same growth as s3_e, the render fix on), then the recipe measured there - a growth run, to be proposed to Astra with the
rest, not started on my own tonight. The viewer keeps the fix on and says so in its label; the measured main line stays as it was.
(The off arm gave 11 and 18 deaths again - the same as F1 / F2's recipe arm.)

## HC1 result (A2 room 9104, recipe, 64 bodies, 3,000 beats; deaths; water / food fills)
| start | old re-read (every living body re-read at any death) | corrected (reborn rows only) |
|---|---|---|
| rep 0 | 11; 797 / 622 | 14; 751 / 629 |
| rep 1 | 18; 785 / 552 | 20; 793 / 574 |
The correction is the default from now (ATANOR_OLD_REREAD=1 keeps the old). It moves the recipe little: deaths +3 and +2, fills within
6%. The main line's reference from now is 14 / 20 deaths; F1 / F2's arms were all measured with the old re-read and compare among
themselves as before. Not re-measured with the correction: the lever world (where deaths are frequent and the old re-read ran every few
beats in the native arm) - MC1's arms all carried it alike.
Seen on the way: the old arm gave 11 and 18 for the third time (F1 / F2, RF1, here). In this room at this size the recipe run IS
repeatable; the non-repeatability I wrote of is the lever world's (281 / 225 / 546) and the pocket room's. I had said it of everything.

## DR1b result (body driving in a fixed frame; 768 trials an arm; against DR1 where I scrambled the map each round)
| arm | DR1 (scrambled) | DR1b (fixed frame) | by third of the test |
|---|---|---|---|
| own (hungry, food 2.5 cells away, 120 beats) | 14.7%, 38 beats | 34.4%, 37 beats | .24 -> .37 -> .42 |
| told the direction | 47.9%, 46 beats | 71.5%, 25 beats | .54 -> .79 -> .82 |
| the judge's script (unchanged) | 85.7%, 7 beats | - | |
By bearing, told: 77% / 75% / 74% / 64% / 69% (0 / 45 / 90 / 135 / 180 degrees); own: 52% / 36% / 30% / 28% / 35%.
I was wrong twice. First in the test (the scrambled map). Then in the audit two hours ago, where I wrote that the told arm did not use
the map and stood: it rose from 48% to 72%. Both DR1 numbers are withdrawn.
What stands now: told where the food is, the being drives its body there and fills in 72% of trials (82% in the last third; the judge's
own script 86%), and it gets better inside the test. So "it cannot drive its body" is mostly not true - most of that was my harness.
Left alone it fills 34% (52% when the food is straight ahead, about 30% when it is to the side or behind), with turns still as often
away as toward (5.4 toward, 4.2 away at 135 degrees). The gap that remains is between knowing where and being told where - the seat, not
the steering. The pocket-room read (chain 3: beside the food, no turn) was in a proper frame and is untouched by this.
The founder's question ("not intelligent, or cannot drive its body?") gets a different answer than I gave on the day: it drives.

## RG1: a being grown in the corrected world (registered before the run, 2026-11-28; founder: "grow it now")
Why: RF1 - the world drew sky above every spring; s3_e grew in that world and dies more when it is corrected (11 -> 30, 18 -> 19). The
reason I gave (it never saw a spring drawn rightly) is not measured. This measures it.
One change: the same growth as s3_e (tools/s3_worlds 9104_0 9105_1 9106_0, ATANOR_EYE=1.1, ordinary body, 64 bodies, the tool unchanged
- its re-read at rebirth is the old one, as in s3_e's growth) with ATANOR_RENDER_FIX=1. Saved as probe-work/s3_r.
Then: A2 room 9104, the recipe (TURN_ONCE, MISMATCH, LEARNED_TRUST=1), eye 1.1, 64 bodies, 3,000 beats, two starts, the corrected
re-read (today's default), three arms run together: s3_e fix off (the main line as it stands; HC1 gave 14 / 20), s3_r fix on, s3_r fix
off (what the new being does in the world it did not grow in).
Judge: the corrected world with its own being becomes the room's main line (being s3_r, RENDER_FIX on) if s3_r fix-on has deaths not
higher than s3_e fix-off in both starts. If higher in both: the corrected world is harder for this kind of being, not just unfamiliar -
said so, the main line stays, and the wrong world is flagged on every room number until that is understood. Split: a third start.
Read too: fills, wait, s3_r in the wrong world (if it also dies more there, "unfamiliar picture" is supported from the other side).
Limits said before: one growth is one sample - s3_e against s3_r differ by the fix AND by the chance of a growth (no second growth of
either exists); the room measured is one of the three it grew in, as for s3_e.

# Astra's reply to the 11-28 bundle (relayed by the founder that night) - what it decides
1. Turning: reuse the gesture-proposing interface, change the cue. The lever organ pools a gesture's effect and applies it to the present
   lack; nothing tells "food on the left" from "food on the right", so the right turn averages away. First pair scenes (same lack,
   like distance, left / right swapped) and see whether the first turn flips with the eye's cue.
2. Driving: DR1b's numbers are the base (alone 34%, told 72%, last third 82%). The largest candidate left is getting a usable direction
   out of its own senses. Body play, if tested: fork one checkpoint, same beats lived, then learning frozen and unseen bearings.
   Continuous joints and a long arm after that.
3. The three closed in the room stay off; keep recording the eye's direction and what followed. Q1 stays a candidate, against 14 / 20.
4. Before the candidate acts in the room: observe only; collect the beats where it would propose another gesture than the one chosen;
   clone the state, run both, compare the real wholeness after the same time; by "food in sight" and "ordinary"; with the sample size.
5. Regrow in the corrected world: yes, the room's next reference being. Keep s3_e with the old picture. If possible grow one in each
   picture on the same budget and evaluate both on both (2 x 2). Tag earlier room results with the renderer; cite DR1b, not DR1.
6. Per-body statistics in the lever world: FIRST. Same version (with the re-read fix): no candidate / 16 bodies sharing / each body its
   own (statistics and running traces both unmixed); learning against each body's own count of accepted presses; one run at a time.
7. Classic games: after per-body learning and turning by its own sight; then a good stage-3 ground (one being going there and back).
The scene she wants from the room: the same being, equally lacking, food on the left -> turns left, on the right -> turns right, and goes
on to its first fill; no "turn to the food" put in; gone when sight and past gesture are unpaired.

## MC2: does each body learn the wiring from its own life? (Astra's 6; registered before the run, 2026-11-28)
Lever world as MC1, today's tool (re-read fix, life-boundary fix). Arms, seeds 9601 and 9602, one run at a time:
  none   - no candidate
  shared - Astra's organ, one statistic for 16 bodies (MC1's choice arm)
  own    - sixteen of the same organ, one per body: its statistic, its running trace and its set of gestures it may propose are its own;
           nothing of another body enters (her class, one instance a body, imported at run time as before)
Judge: a body learns it from its own life if in BOTH starts the own arm's causal share at the end of phase 2 AND of phase 3 is nearer
shared's than none's, and its deaths after the swap are under half of none's. If it is nearer none's in both: the gain needs the pooled
record at this length of life - said so. Split: said, no verdict.
Read (Astra's): per body, accepted lone presses and the causal share in 500-beat windows - the share against the body's own count of
accepted presses, for shared and own, before and after the swap (does own catch up after the same number of direct experiences?).
Limits said before: a death does not clear a body's statistic in the own arm (one continuing self over rebirths, as the being's other
memory); the 20-beat window and the .995 fading are hers; with one body's presses the statistic fades faster than it fills if presses
are rare (about 1 accepted press in 25 beats).

## LR1: Astra's scene as a baseline - does the first turn go to the side the food is on? (registered before the run, 2026-11-28)
Read-only addition to tools/drive_test.py (nothing in the being changes): per trial, the first turning gesture and the side the food
stood on at the start (bearings +-45, +-90, +-135; same lack .4, same distance 2.5 cells, the two sides mirrored by construction).
Arms: own (the being as it is, recipe) and told (the judge gives the direction), fixed frame, 768 trials each, as DR1b.
Reported: share of trials with any turn; the first turn's share toward the food's side (chance .5); the same by bearing and by third of
the test; fills after a first turn toward against away.
Fixed readings: own toward-share within .5 +- .05 -> the being's first turn does not use where the food is (the baseline Astra's
candidate with an eye cue must beat); above .6 -> it already does in part and the gap is elsewhere; told is the ceiling of this body with
the direction given. No adoption follows from this run.

# THREE SCENES (founder 2026-11-28 night: "go by three scenes, break through one at a time"; atanor_os/EMERGE_PLAN.md, same date)
One wall: what it knows does not become what it does now. No more tuning of the room's survival numbers. Scene 1 = MC2 (one body
re-finds the swapped lever from its own life). Scene 2 = left / right: the first turn goes to the food's side and ends in a fill (LR1 is
its baseline). Scene 3 = the first meeting with food at a new place (pocket room b). Bars are in the plan file, fixed before each run;
every scene carries an unpairing control from the start, per-body statistics, no rule put in, and no part fitted to that scene alone.
Housekeeping at the start (founder: "take down what is useless in the background"): the lever-world viewer (8780) stopped - it showed
the old native being on the old tool; the room viewer (8768, dashboard 8777) stays. Nothing of others was touched.

# VOICE (side line; founder 2026-11-28 night: "start with babbling; connect the ear too")
The mouth: CHIMERA (github jamesondh/chimera-vocal-synth, MIT, fetched with the founder's approval into ext/, nothing of it copied
here) - a physical model of an airway; sound comes only from breath pressure and the posture of tongue, lips, jaw. A small program of
mine wraps it: control values in, 48 kHz sound out; no text, no phonemes, no stored sound. Checked on the desktop CPU: 7-14% of one core
in real time; the same input gives the same bytes; with four values opened in three steps each, 72 of 81 postures sound and nearly all
differ to a 16-band ear (pairs nearer than 0.3 log units: 0.2%); below a breath pressure of about 4 there is no sound.
Standing of this line: beside the three scenes, CPU only, not a scene and not a gate. It is NOT the being yet: a mouth is a new motor
branch and the grown being's gesture space is fixed, so this first step is the loop alone (as tools/lever2.py was before the whole being
went into the lever world). Said so that it is not read as "ATANOR babbles". To tell Astra before it goes into the body.

## VO1: babbling - does lived babble teach "this mouth gesture from here -> this is what my ear will hear"? (registered before the run)
Body: 8 mouths (8 bodies), a beat = 0.2 s of sound. Mouth gestures as the body's other gestures are: four values (tongue front-back,
tongue height, lip opening, breath pressure), each a step down / hold / step up a beat (81 gestures), clipped at the limits. Senses: the
ear (16 bands, log energy of the beat just made - its own voice heard) and the felt posture of the four values (as it feels its head's
tilt). No sound is named or rewarded.
Life: 3,000 beats of babble a body (a random gesture, held 1-4 beats). A forecaster of the kind the being already has for its body
(Going's forecast of its own gestures) learns online from the lived beats only: (heard now, felt posture, gesture) -> heard next.
Test 1 (knows its mouth), on the last 20% of beats, never trained on: forecast error against two cheap guesses - "I will hear what I
hear now" and "the average sound". Reading fixed: it knows its mouth if its error is at least 30% under BOTH; else not shown.
Test 2 (drives its mouth when told, the DR1b "told" arm of the voice; a judge-side diagnostic, NOT a want put into the being): another
mouth holds a random posture for 3 beats and that sound is what the body is given as "make this"; from a random posture it picks each
beat the gesture whose forecast sound is nearest; 12 beats; 200 trials. Arms: own forecast / random gestures / the judge's hand moving
the posture straight to the other's (the body's best). Reported: share of the starting ear-distance closed (median). Reading fixed: it
drives its mouth when told if it closes at least half of what the judge's hand closes and random closes less than a quarter of that.
What this cannot show: wanting to make a sound (nothing here wants), meaning, or exchange with another - that is the next step, where a
response changes its insides. The four values, the step sizes and the 0.2 s beat are mine.

## VO1 result (8 mouths, 3,000 beats of babble each, 19,200 lived body-beats learned from; CPU, 18 minutes)
Test 1, knows its mouth (4,800 beats never trained on; error = mean squared difference of the 16-band ear):
  its forecast .0122 | "what I hear now" .1126 | "the average sound" .3813 -> 89% under the better guess. MET (bar: 30% under both).
  On the 4,150 beats where the sound changed: forecast .0128 against .1302; the direction of the change it foresaw agrees with the
  real one (cosine .78).
Test 2, drives its mouth when told (200 trials, 12 beats; share of the starting ear-distance closed, median):
  own forecast .81 | random gestures -.04 | the judge's hand .92 -> MET (bar: half of the hand's, random under a quarter).
  End distance .161 (own) against .072 (hand) from a start of .735.
So the loop closes: from babble alone it comes to know what a mouth gesture will sound like from where its mouth is, and with that it
can bring its mouth to a sound another mouth made - by ear, no posture given.
What this is not, said again: not the being (the loop alone; one forecaster learned from all 8 mouths' babble pooled - the same pooled
statistic that MC1b warned of; per-mouth not run); not wanting (the "make this" was the judge's); the other mouth is the same model as
its own (a parrot hearing its own kind; a different voice or a real microphone not tried); the held-out beats are later beats of the
same babble, not a separate mouth; one start. The four values, the steps and the beat are mine.
Next, if this line goes on: (1) per-mouth learning; (2) an other that answers one kind of sound with something that changes the body's
insides - the same question as the lever, with the mouth as the hand; (3) on the laptop. To Astra before it enters the body.

## RG1 result (growth s3_r: as s3_e but in the corrected picture; then A2 room 9104, recipe, 64 bodies, 3,000 beats; deaths; water / food fills)
Growth (need at the end of each stay, as s3_e's log): 5.52 / 7.82 / 8.21 / 7.14; no deaths in the last 1,500 beats of any stay.
| arm | rep 0 | rep 1 |
|---|---|---|
| s3_e, old picture (the main line) | 14; 751 / 629 | 20; 793 / 574 |
| s3_r, corrected picture (its own) | 31; 708 / 589 | 37; 659 / 578 |
| s3_r, old picture (never seen by it) | 12; 896 / 733 | 8; 846 / 701 |
By the registered judge: s3_r in the corrected world dies more than the main line in both starts (31 > 14, 37 > 20). The corrected
world with its own being does NOT become the main line. As registered I say: the corrected world is harder for this kind of being, not
just unfamiliar - and my explanation of RF1 ("it never saw a spring drawn rightly") is refuted: the being that grew in the corrected
picture does best in the old, wrong picture it never saw (12, 8 deaths; fills +15-20% over the main line), and worst in its own.
What I think this is (a guess, not measured): the fault was a beacon. A spring is one cell high; the old renderer drew open sky above
it where the two-cell wall behind should stand, so every spring carried a tall bright column that breaks the wall line and can be seen
from far and from any side. The corrected picture takes the column away and leaves a low box before a wall. If so, part of what I
counted as "the eye says the right place" (pocket room: 46 of 55) and of every room survival number leaned on a mark that should not
exist. To be measured before anything else in the room: from how far and over what share of bearings a spring is picked out by the eye,
old picture against corrected (judge-side read of the eye's own output, no being changed).
Also seen, not judged: in the old picture s3_r beats s3_e in both starts. One growth each - the difference may be the chance of a
growth. The 2 x 2 Astra asked for needs a second old-picture growth on the same budget to say more.
Decision: the main line stays (s3_e, old picture) only as the reference the past numbers were measured against; every room number of
this file is flagged "old picture (sky column over springs)". The three scenes are to be measured in the corrected picture (the plan
file says so); the beacon read comes first, since scene 3 is exactly "finding food at a new place".

## LR1 result (the first turn against the food's side; fixed frame, 768 trials an arm, 672 with the food off to a side)
| arm | turned at all | first turn toward the food's side | by bearing 45 / 90 / 135 | by third of the test | fills (all trials) |
|---|---|---|---|---|---|
| own | 98% | .577 | .61 / .56 / .57 | .54 -> .56 -> .63 | 34% |
| told the direction | 97% | .742 | .81 / .79 / .72 | .71 -> .74 -> .78 | 72% |
By the readings fixed before: own is neither within .5 +- .05 nor above .6 - a weak lean, said as it is. Alone, the first turn is
nearly a coin (58%) and rises a little inside the test; a first turn toward the food is followed by a fill in 34% of trials against 26%
after a turn away. Told the direction, the first turn goes the right way three times in four, and that is the ceiling of this body and
this chooser with the direction given - not 1.0.
The bar of scene 2, fixed again now as the plan file said (before any organ is run): first turn toward the food's side at least .70
(told's .74 less .05) and fills at least .57 (0.8 x told's .715), per-body learning, and back within .58 +- .05 (today's own) when
sight and past gesture are unpaired. This was measured in the old picture with s3_e; if the scenes move to the corrected picture the
baseline is re-run there first and the bar re-derived the same way.

## BC1: was the render fault a beacon? (judge-side read of the picture only; registered before the run, 2026-11-28)
Room 9104 (and the pocket room), eye 1.1, no being. A body is put on every floor cell facing the food spring (and again facing 45
degrees off it). Three pictures of each view: old renderer, corrected renderer, and the old renderer with the spring taken out of the
map. Counted per view: pixels that change when the spring is there ("what in the picture says a spring is here"), split above / below
the horizon, old against corrected; by distance to the spring; and the share of views in which anything of the spring shows at all.
Reading fixed: a beacon if, beyond 4 cells, the old picture carries at least twice the spring-pixels of the corrected one or shows
the spring in at least 1.5 times as many views; else my guess is wrong and RG1's reason is looked for elsewhere.

## BC1 result (room 9104, eye 1.1, a body on each of the 56 floor cells facing the spring; old picture against corrected)
By the reading fixed before the run: NOT a beacon in the sense I guessed. A spring shows from exactly the same views in both pictures
(beyond 4 cells: 67% of views at 4-6 cells, 18% at 6-9, none beyond 9, old = corrected) and over the same pixels. The sky column does
not make a spring visible from farther or from more places.
What does differ is how strongly those pixels stand out: summed difference from the same view without the spring is 1.8-3.0 times
larger in the old picture at every distance (4-6 cells: 187k against 102k for water, 147k against 63k for food, on the 0-255 scale).
So the old picture marks a spring more loudly in the same places, not in more places.
Two faults of mine in this read: (1) my thresholds (.02, .25) assumed a 0-1 picture; the picture is 0-255, so "strong pixels" equals
"any pixel" and the pixel counts carry nothing beyond which pixels changed. (2) Found by it: the corrected renderer draws the wall
behind a spring WITHOUT the face tint that every other wall has (the cue colours), so above each spring there is still a patch that
differs from the wall around it - a second, weaker mark that should not exist. World fix 2 is itself faulty.
Where this leaves RG1: its cause is not found. "Unfamiliar picture" is refuted (RG1), "visible from farther" is refuted (here);
"marked less loudly, so the eye picks springs out less" is open and so is "the untinted patch misleads". No being is to be grown again
until the corrected renderer is itself correct (tint on the wall behind a spring) - that is the next world correction, then one growth
in it. The scenes' picture is decided after that; until then lever results (no picture of springs involved) are untouched by any of it.

## MC2 result (scene 1; lever world, 16 bodies, 9,000 beats, one run at a time; deaths linked / apart / swapped; causal share end of phase 2, 3)
| arm | start 9601 | start 9602 |
|---|---|---|
| none | 49 / 140 / 347; .658, .436 | 45 / 111 / 545; .734, .290 |
| shared (one statistic for 16 bodies) | 33 / 14 / 12; .942, .951 | 46 / 9 / 16; .954, .958 |
| own (each body its own statistic, trace and gestures) | 48 / 15 / 33; .887, .860 | 46 / 24 / 23; .873, .896 |
By the registered judge: MET. In both starts the own arm's share is nearer shared's than none's in both phases (midpoints .80 / .69 and
.84 / .62) and its deaths after the swap (33, 23) are under half of none's (347, 545) - a tenth to a twentieth.
Each body, not the average: in the last 2,000 beats after the swap every one of the 32 bodies (two starts) presses the causal lever at
least 75% of the time (.75-.94 and .83-.93). No body is carried by the others, because nothing of the others reaches it.
Astra's read (share against the body's own count of accepted lone presses): after the swap a body is at .66-.67 in the first 500 beats
(0-27 presses of its own) and at .86-.87 in the next (27-55 presses); it then stays at .84-.90. Shared: .72-.79, then .95. So one body
re-finds the cause within about thirty presses of its own, as fast as the crowd does. What it does not do is catch up: own levels off
near .87, shared near .95, and more presses do not close it (190 presses later the same). The pooled record buys a higher plateau, not
a faster start. A likely reason, not measured: her statistic fades by .995 a beat, and one body's presses (about one in 25 beats) fill
it more slowly than it fades.
What is not yet shown for the own arm: the unpairing control. MC1c showed it for the shared organ; the plan says every scene carries
one. Scene 1 is called passed only when MC2b below is read.
Other limits as registered: a death does not clear a body's statistic; the window and fading are hers; the device pairs a gesture with
its outcome closely; one tool version, two starts.

## MC2b: the own arm with the gesture record unpaired (registered before the run)
As MC2's own arm, but each body's organ is told a random gesture instead of the one that body made (the change of its lacks true, the
gestures it may propose still its own) - MC1c's control, per body. Seeds 9601, 9602, one at a time.
Reading fixed: scene 1 stands if in both starts the share at the end of phase 2 is under none's + .05 (.71, .78) and deaths while
apart are not under none's (140, 111); the swapped phase is read but not judged (MC1c showed a lever held by chance can be the good
one after the swap). If the unpaired arm keeps the gain while apart, scene 1 is NOT passed and I say so.

## MC2b result (the own arm with each body's gesture record unpaired; two starts)
| start | deaths linked / apart / swapped | causal share end of phase 2, 3 |
|---|---|---|
| 9601 | 53 / 241 / 287 | .501, .531 |
| 9602 | 50 / 277 / 291 | .487, .564 |
By the reading fixed before: the share while apart (.50, .49) is under none's + .05 (.71, .78) and deaths while apart (241, 277) are
above none's (140, 111). Unpaired, a body's own organ finds nothing - it sits at chance in both phases and costs lives. Scene 1 stands.

# SCENE 1 PASSED (2026-11-28 night): one body re-finds the swapped lever from its own life
Bar (MC2's judge) met in both starts; every one of 32 bodies at or above .75 after the swap; re-found within about thirty presses of
its own; gone when its gesture record is unpaired (MC2b). This is the first gate of intellectual stage I as the roadmap words it: by
its own action it tells which of two changes that used to come together brings the change in its insides, and revises when the wiring
is changed without a sign.
What the pass consists of, so it is not read as more: the whole grown being (s3_e) unmodified, plus one organ of Astra's at the
re-choice beat (her class, one instance a body), in a closed cell with two hand gestures. The organ replaces the being's own pick at
98% of re-choices - in this world the rest of the being hardly chooses. Its plateau alone (.87) is under the pooled one (.95). A
gesture and its outcome are 8 beats apart and nothing else happens in the cell. The window (20 beats) and the fading are hers, chosen
by a designer. Device-size and energy lines for this capability are not measured (the roadmap asks for them beside every capability):
16 bodies on the desktop GPU, about 16-24 minutes for 9,000 beats; the organ's own tensors are about 18 KB for 8 bodies pooled (her
figure), per body not counted.
Not passed by this: scene 2 (the cue is missing - the organ cannot tell left from right) and scene 3.

## World fix 2b (2026-11-28 night): the corrected renderer corrected - the wall behind a spring now carries its face tint
Check (tools/beacon_read, room 9104, the same 56 views): pixels that say "a spring is here", old picture / fix as it was / fix now -
at 0-2 cells 31,793 / 31,793 / 7,248; at 4-6 cells 1,687 / 1,687 / 919; above the horizon 14,300 / 14,300 / 0 at 0-2 cells and 0 at
every distance now. So until tonight the "fixed" picture still marked the whole column above every spring (a wall of the wrong colour
in place of sky); s3_r grew in that. Now only the spring's own one-cell box differs from the room without it, and the summed contrast
is 3-6 times lower than in the old picture. The true room says much less about where a spring is than any picture a being of ours has
lived in. Flag unchanged (ATANOR_RENDER_FIX=1), default still off; RF1 and RG1 were run with the faulty fix and are labelled so.

## RG2: a being grown in the truly corrected picture (registered before the run)
Growth exactly as s3_e and s3_r (s3_worlds 9104_0 9105_1 9106_0, ATANOR_EYE=1.1, 64 bodies) with ATANOR_RENDER_FIX=1 on tonight's
renderer; saved as probe-work/s3_q. Then A2 room 9104, recipe, eye 1.1, 64 bodies, 3,000 beats, two starts, one run at a time:
s3_e old picture (reference: 14 / 20), s3_q corrected picture, s3_q old picture.
Judge as RG1: the corrected world with its own being becomes the room's main line if s3_q's deaths there are not higher than the
reference in both starts. Said before the run: I expect it to die more - the picture now carries a third to a sixth of the mark a
spring had. If so, that is not a reason to go back: a being that lives by a drawing fault is not evidence of finding food. What follows
then is Astra's and the founder's to decide; my proposal will be that scenes 2 and 3 are measured in the corrected room with the being
grown there, whatever its survival number, and that the old room numbers stay flagged.

## RG2 result (s3_q grown in the truly corrected picture; A2 room 9104, recipe, 64 bodies, 3,000 beats; deaths; water / food fills)
Growth (deaths, need at the end of each stay): .68, 2.16 / 0, 7.17 / 0, 7.72 / 0, 5.52 (s3_e's kind of log; the first stay ended with
deaths still occurring, which neither s3_e nor s3_r showed).
| arm | rep 0 | rep 1 |
|---|---|---|
| s3_e, old picture (reference) | 14; 751 / 629 | 20; 793 / 574 |
| s3_q, corrected picture (its own) | 80; 394 / 406 | 54; 538 / 483 |
| s3_q, old picture | 33; 692 / 588 | 32; 660 / 570 |
By the registered judge: not the main line (80 > 14, 54 > 20). As I said before the run it dies more: three to six times, with fills
down by a quarter to a half. In the room drawn rightly - a spring is a one-cell box before a two-cell wall and nothing else - this
eye and this chooser find springs poorly. s3_q is also worse than s3_e in the old picture (33, 32 against 14, 20): what it grew with
gave it less to learn from.
Reading, plainly: the room's survival numbers of the last weeks rested in part on a drawing fault that put a column over every spring.
The honest floor of life stage 1 is this row (80 / 54 deaths in 3,000 beats, 64 bodies), not 14 / 20.
Decision of mine within my remit: nothing is switched. The reference numbers stay flagged "old picture". Proposed to Astra (bundle,
question 10): scenes 2 and 3 and their baselines in the corrected room with s3_q. Not decided here.

# SCENE 2 work
## SC2: the situated gesture candidate (atanor_os/emerge/cue_chain.py; registered before any run, 2026-11-28 night)
Why: scene 1's organ (Astra's) pools a gesture's effect over all situations; it cannot tell food on the left from food on the right
(her answer 1: keep the interface, change the cue). Mine, built beside her prototype and to be compared with it in the same frame when
it comes (told to her: bundle question 12).
The organ, whole: per body, a table over (cue, gesture component) - legs 6, neck 5, hand 3, as her organ splits a gesture - of what the
component brought there, and a value for each cue. The only reward is the change of the body's own wholeness over a beat. A late outcome
reaches earlier gestures through a fading trace (factor .95 x .9 a beat) in place of her fixed 20-beat window; the cue's value lets "it
led to a better situation" count before the insides change. At a re-choice beat it proposes the gesture whose components sum highest
in the present cue, if every component has been tried there at least 3 times and the sum beats the being's own pick. Numbers that are
mine: .95, .9, the rate .1, the 3. No rule of where to turn; nothing says what a cue means.
Is this allowed (founder: no Dreamer, not a probability calculator; value learning only with the body's own wholeness as reward)?
My reading: yes - bedrock-only value, a table the size of a postcard per body, no imagination, no planner. Astra's judgment asked.
Ladder (the scene is not passed by any step before the last):
 A. One cue (the lever world): the same organ must re-pass scene 1 - MC2's judge against today's none / shared / own numbers, two
    starts; else it is not "one interface" and I say so.
 B. The judge's cue (the true bearing of the food in 8 sectors x near / far, 16 cues; open room, fixed frame, as LR1): does the right
    content at this seat give the scene? Arms: own being without the organ (LR1's baseline, same length), organ per body, organ per
    body with the cue of ANOTHER body (the unpairing control, from the start), organ with one table shared by all bodies (diagnostic:
    is one body's life too short?). 60 rounds of 120 beats (five times LR1's length; each body lives its own 60 trials).
    Read on the last third of rounds, learning going on: first turn toward the food's side, fills. Scene 2's bars (.70, .57) are the
    yardstick but B cannot pass the scene - the cue is the judge's.
 C. Its own eye's cue, in the rightly drawn room, learning frozen for the test on bearings it did not train on - registered when B
    is read.

# Astra's second reply (11-28 late night, relayed by the founder) - decisions
- Scene 1 stands as passed. Kept apart: "learned all of it within one life" is not claimed (the statistic is kept over rebirths).
- The room's official floor: the tint-corrected renderer and s3_q. Old results carry the mark "sky column". Re-measure in the right
  room the alone and told-the-direction baselines. The spring's shape stays fixed for this test (changing shape / colour / height
  independently of the kind of resource is a fair later experiment).
- First cue: the eye's own body-frame bearing (sr_bb) is enough. My 8-sector table and her continuous prototype get the same
  observation; judge's bearing first, own eye second. If it fails with the judge's cue: the gesture record / the seat. Only with its own
  eye: the eye's accuracy, misses, timing. My time-difference value learning is within bounds as long as it learns from the change of
  wholeness and no fill answer or turn command enters the policy.
- Adoption in the room: first turn .70 AND fills .57, per body, the unpairing control; bodies that never turned and bodies whose eye
  never found the spring stay in the denominator. Where the candidate proposes another gesture than the pick: clone the state, change
  only the first gesture, compare. The three closed in the room stay off; Q1 a candidate.
- Body play only after a lack of experience is shown (bodies that lived both sides turn well, one side only fail).
- Fading unchanged (her synthetic lever: per-beat fading 100% after the swap, fading only on experience 41%). Statistics kept over a
  rebirth, the running gesture-outcome pairs cut - as it is.
- Voice: on the side, "one mouth from its own babble" first; the social test and classic games after the three scenes.
- Her scene-2 prototype is in her repo at 17c498b (SCENE2_HANDOFF.md): per body, 12.6 KB, the sight cue held from before the movement
  and paired with the lacks' change up to 20 beats later; synthetic left / right 99.8% (first design 65.8%; unpaired 53.5%). Not
  fetched yet - each fetch of her repo is the founder's to approve.

## SC2-B moved to the right room (amends SC2's step B before any of its runs finished; the old-picture runs were stopped unread)
My launch of step B used s3_e in the old picture; one arm had run 9 minutes when Astra's decision came. Stopped, nothing read.
(Also: with two lever runs beside it the GPU stood at 15.7 of 16.3 GB - my estimate of three runs at once was wrong again; from now the
memory is read after each launch, and an open-room run goes with at most one other run.)
Step B as it now stands: open room, fixed frame, the rightly drawn picture (ATANOR_RENDER_FIX=1, tonight's renderer), being s3_q,
recipe, 64 bodies, 60 rounds of 120 beats. Arms: none (alone - the new baseline), told (the judge gives the direction - the new
ceiling), chain per body with the judge's cue, the same with another body's cue (unpairing), chain with one shared table (diagnostic).
Read on the last third of rounds: first turn toward the food's side and fills, every trial in the denominator (a body that never turned
counts as not toward). The bars for the scene are re-derived from these baselines the way LR1's were (toward: told's less .05; fills:
0.8 x told's) and written down before step C runs.

## SC2-B extended: Astra's prototype beside mine (her repo at 17c498b, fetched with the founder's approval; registered before its runs)
Her organ (research/cue_motor.py, imported at run time): per body, the sight cue frozen at the start of a gesture - strength x (cos, sin)
of the bearing, 8 soft directions - paired with the two lacks' change up to 20 beats later; whole gestures as units (90), not components;
it proposes only where both its candidate and the being's pick have support in a like direction.
Added arms of step B (right room, s3_q, the judge's bearing as the cue, 60 rounds): proto, proto_other (another body's cue). Read as
the others. Her last gate, the same code in the lever world with the constant look (1, 0): arm proto2, seeds 9601 and 9602, MC2's
judge - beside mine (sc2a_chain).
Known before: her whole-gesture units are sparser than my components over 90 gestures (her own note); mine has no fading at all.

## SC2 step A result: the situated candidate with one cue in the lever world (per body; 16 bodies, 9,000 beats; deaths linked / apart / swapped)
| arm | start 9601 | start 9602 |
|---|---|---|
| none (MC2) | 49 / 140 / 347; .658, .436 | 45 / 111 / 545; .734, .290 |
| Astra's organ, per body (MC2) | 48 / 15 / 33; .887, .860 | 46 / 24 / 23; .873, .896 |
| cue_chain, per body | 51 / 22 / 125; .966, .921 | 48 / 46 / 55; .963, .958 |
| cue_chain told a random gesture | 53 / 163 / 326; .697, .580 | 59 / 227 / 284; .659, .685 |
By MC2's judge: met in both starts (share nearer shared's than none's in both phases; deaths after the swap 125 and 55, under half of
347 and 545). By MC2b's reading for the unpaired arm: met (share while apart .70, .66 - under none's + .05 = .71, .78, the first by
.01; deaths while apart 163, 227, not under none's 140, 111). The same organ that is to carry scene 2 re-passes scene 1.
Not as clean as hers, and said: after the swap two of the 16 bodies of start 9601 stayed on the old lever (.30, .45; the other 30
bodies of both starts .80-.99), and deaths after the swap are 125 / 55 against her 33 / 23. Its plateau is higher (.96 against .87);
its revising is less even. Likely because nothing in it fades: a body that learned the first wiring firmly unlearns it only by
contrary experience, and a body pressing the old lever gets little of that. Not measured. Astra's lesson on fading (per beat, not per
experience) stands against my design here.
The unpaired arm does not fall to chance (.66-.70 while apart): told nonsense, the organ's sums are near equal and the being's own
pull decides - that is the level of the being without any organ (.66, .73).

# Astra's third reply (11-28, near midnight; to atanor_os/ASTRA_PARALLEL_1128.md) - decisions
- Open now, beside the scenes and off the GPU: line 1, "seen and lived". Her first prototype (CPU, 200 starts, synthetic two levers):
  right first press with no showing 46%, a right showing 100%, a wrong showing 0%, a showing whose gesture is ambiguous 46%; presses to
  four right in a row 5 / 4 / 5 / 5 (median); bodies that fail to reach four in a row within 16 presses after a swap 17 / 0 / 27 / 17 of
  200. After a showing alone the count of direct experience was 0 in every start. With the other's movement unchanged and only the way
  its outcome shows changed, the right first press fell to 34.5% - the first thing to look at when integrated. What is shown as saved
  direct experience in this easy device: one press (median). Finding events in real video by itself is open.
- My part: in the same scene-1 body compare no showing / right / wrong, and add the control "the same outward change replayed with no
  gesture"; report the right first press and the number of bodies that, taught wrong, never recover.
- Line 2 (neighbour devices): her hand-over lists the telling experiments; start with "an outcome that comes without a press" since it
  overlaps the control above. Line 3 (memory): fix the interface now (cue, gesture, change, with source, body boundary, count of direct
  confirmation); widen storage after scene 3. Line 4 (ear and mouth): one mouth's babble on the CPU, then the social test. Line 5
  (eye for real video): synthetic tests and proposed bars are in her hand-over; data and a new eye later. Line 6 (self-check and
  efficiency): always - before integrating, that an observe-only CPU run keeps the old trajectory, and that another's act just before a
  death or a body hand-over does not enter the new body's own experience.
- Efficiency bar from now: joules to the same capability over the whole line (watching included), not presses saved alone. Her
  prototype: 4,044 bytes a body (90 gestures, 2 channels), p95 .1 microseconds holding, 9.5 re-choosing, desktop CPU.
- Her code and note are in her repo at a5af858 (OBSERVATION_HANDOFF.md) - not fetched; the founder's approval asked.

## SC2 step B result (open room, rightly drawn, s3_q, 64 bodies, 60 rounds of 120 beats; the judge's bearing as the cue; fills by third of
## the rounds; first turn toward the food's side over ALL off-side trials, by third)
| arm | fills | first turn toward | note |
|---|---|---|---|
| none (the being alone) | .75 / .93 / .98 | .66 / .65 / .66 | the new baseline |
| told the direction | .84 / .94 / .95 | .73 / .71 / .70 | the new ceiling |
| cue_chain per body, the judge's cue | .83 / .98 / .99 | .62 / .68 / .68 | replaced 96% of re-choices |
| cue_chain per body, another body's cue | .41 / .48 / .54 | .56 / .58 / .54 | the unpairing control |
| cue_chain, one table for all bodies | .97 / .995 / .996 | .52 / .52 / .52 | diagnostic; it fills without turning first |
Bars re-derived as registered (toward: told's last third less .05 = .65; fills: 0.8 x told's = .76), last third:
 - cue_chain per body meets both (.68, .99), and unpaired it falls far under (.54, .54) - the cue is used and a wrong one costs dearly.
 - BUT the being alone meets both too (.66, .98). The bars do not separate the organ from no organ. Step B says the seat works and is
   harmless with a right cue and quicker at the start (.75 -> .83 in the first third); it does not say the organ gives the scene.
What this run really found: in the rightly drawn open room s3_q, left alone, comes to fill in 98% of trials within some forty trials
of living there. LR1's "34% alone" was s3_e in the old picture over twelve trials. The scene as I built it - food 2.5 cells away in an
open room, the same room again and again - is passed by practice in that room, without any new organ. Astra's warning about practice
inside the test was right, and my scene 2 is too easy to be a gate. "First turn toward" is also a weak yardstick: told the direction
it is .70-.73, alone .66.
The shared table is a different thing again: 99.6% with the first turn at chance - sixty-four bodies' pooled record finds a way to the
food that does not start with a turn (not looked into).
Where the turn problem was actually seen: beside the food at a NEW place, in a walled room, at a first meeting (pocket room b, chain 3;
old picture, s3_e). That is scene 3's ground. So scene 2 is to be re-set there or folded into scene 3 - proposed to Astra, not decided
here: the yardstick becomes the first meeting (one trial a body, no practice at that place), not the sixtieth.

# SEEN AND LIVED (Astra's line 1; her repo at a5af858, OBSERVATION_HANDOFF.md, fetched with the founder's approval)
## OB1: a showing before the first contact, in the scene-1 body (registered before the run, 2026-11-28 / 29)
Her organ (research/observed_outcomes.py, imported at run time, one instance a body, CPU): it calibrates how its own movement looks
and how an outward change goes with its own lacks' change; from a showing it takes only the seen movement and the seen change after;
its count of direct experience rises only by its own executed gesture and its own measured change.
What is real here and what is the judge's: the being, its body, the lever device and its own presses are the scene-1 ones. The
"seeing" is NOT through the being's eye - no other body is drawn; the judge hands over an event: a vector for how a hand gesture looks
(a fixed random code of the hand component plus noise, the same code for its own gestures and the other's) and a vector for the
outward change (a fixed random linear picture of the two lacks' change plus noise). The judge also marks where an event starts and ends
(16 beats, the device's busy time). So this tests the seat "a showing becomes a candidate, kept apart from what was lived", not sight.
Unit: the hand component (rest / first / second), not the 90 whole gestures - identical-looking gestures cannot be told apart by her
nearest-movement rule; a proposed hand keeps the pick's legs and neck. Mine to answer for.
Life (tools/lever_watch.py; s3_e, eye 1.1, 32 bodies): 500 beats with the device off (hands do nothing; calibration from its own hand
gestures and its own draining), then 8 shown events, then levers apart for 1,500 beats - its first contact - then the wiring swapped
for 1,500. No linked phase: before the first contact it has pressed no working lever. Each arm at 2 seeds x both wirings first
(128 bodies an arm). Her organ alone at the pre-choice seat - NOT stacked on the scene-1 organ: hers reads its own record once a hand
has been tried, so stacking needs a rule of who speaks last, which is not hers or mine to slip in (asked of her).
Arms: watch-only (events recorded, it proposes nothing - the baseline), right showing, wrong showing (the other's wiring reversed),
no-gesture (the same outward changes with the hand at rest), shuffled (the shown movements and changes paired at random).
Reported per arm: right first accepted press; presses to four right in a row at first contact and after the swap (17 = not within 16);
bodies never reaching it after the swap; shown events taken; direct-experience count before contact (must be 0 - else the run is void,
her rule); deaths.
Readings fixed (hers, kept): a right showing lifts the right first press to >= 80% and >= 20 points over watch-only; a wrong one may
cost at most one press in the median to four in a row, at first contact and after the swap; no-gesture and shuffled stay within 10
points of watch-only. Self-checks before reading: watch-only installs no hook (by construction; its noise has its own generator), and
an event open at a death is dropped.
Known before: calibration here is thin - with the device off the only change of its lacks it has lived is draining, so its picture of
"an outward change means this for me" has one direction; whether a shown rise is read as good rests on that.

## Astra's scene-2 prototype in the same frame (her cue_motor.py at 17c498b; per body)
Lever world, constant look (1, 0), 16 bodies, 9,000 beats (her "last gate"): deaths 47 / 100 / 238 and 46 / 90 / 228; causal share
.697, .580 and .722, .582; each body after the swap .49-.67. By MC2's judge: NOT met (share nearer none's than shared's in both
phases; deaths after the swap above half of none's in one start). It replaced 57% of re-choices. Beside it: her scene-1 organ .89 / .86,
cue_chain .97 / .92.
Open room, rightly drawn, s3_q, the judge's bearing: fills .76 / .93 / .94, first turn .64 / .65 / .63; with another body's cue
.77 / .91 / .98, .66 / .63 / .65. It proposed 65 times in 90,957 re-choices (14 in the unpaired arm) - it is the being alone.
As she said before the run: whole gestures as units are too sparse over 90 gestures (times 8 directions); it almost never has support
for both its candidate and the pick. In the lever world, where it does propose, a whole-gesture record splits each hand's outcome over
thirty look-alike gestures. Not a judgment of her idea (the cue frozen at the gesture's start) - of the unit.

# Astra's fourth reply (11-29, with her vocal organ, in its own repository) - decisions for this side
- Scenes 2 and 3: the same walled room, ONE first meeting, two judgments kept apart. Scene 2: having first seen the food from the side,
  does it turn and try. Scene 3: does it come to its first fill at all, the failures before that chance included. The open-room
  repeated test stays as a measure of practice at driving the body.
- Seen and lived: ATANOR judges once - a showing gives a weak first expectation, direct experience then corrects that expectation's
  error. Calibration belongs on a separate device, met before the target lever, where both lacks' rise and fall are lived, and those
  contacts are counted in the ledger. cue_chain's fading: do not copy .995; compare the recovery time and deaths of the bodies that
  missed the swap first.
- Voice (her repo; nothing fetched here): one mouth from its own babble forecasts its next sound (.146 against .305 / .297) and closes
  88.6% / 90.5% (a longer tract) of what the best of 24 candidates can, unpaired -11.9% / -9.5%; on timbre alone 44.6% / 48.3%. Mouth
  physiology and the choice to sound stay apart: load may colour the voice; when to sound and to whom is ATANOR's. Her next scene: a
  partner that used to answer falls silent. After the three scenes on this side.

## OB1 amended before any of its runs (the queue was stopped unstarted): the calibration device
As Astra asks: the 500 beats before the showing are no longer "device off". Either hand works a calibration device - the same for both
hands: 8 beats after an accepted press a rise (+.30 of the lower inside) or a fall (-.10 of both) by a coin; busy 16 beats. So the body
lives both directions of change for both lacks before the showing, and neither hand is better. These contacts are counted and reported
(calibration_contacts); they go to the organ's calibration only, not to its record of direct experience, which stays 0 for the target
wiring until the first contact (her probe's design). Everything else as registered. Short trial (8 bodies): first press right .63 with
a right showing, agreement .20 - the thin-calibration guess of mine was not the reason; to be read from the full runs.

# SCENES 2 AND 3 re-set (Astra's fourth reply): one first meeting in a walled room, two judgments
## SC23-0: the baseline in the rightly drawn pocket room (registered before the run, 2026-11-29)
Pocket room b (tools/s5_space --test strong --cond b --chain 1: the food stands by the pocket's mouth for 2,000 beats, then at the top;
the first meeting with it at the new place, one meeting a body), 64 bodies, 2,000 + 2,000 beats, the rightly drawn picture
(ATANOR_RENDER_FIX=1), being s3_q, the recipe, seeds 9501 and 9502. No organ added. (The old-picture read of this was s3_e: 33 of 64
died before their first fill; of 15 that died beside the food, 12 had a filling beat if only the direction had been right.)
The two judgments, fixed now from what the tool already counts:
 scene 2 (turns and tries): of the bodies that stood beside the food lacking (within 1.9 cells, food store under .7), the share that
   came to face it in reach with the hand or filled, before dying; and the died-beside read (bearing, hand, turns, the "if only the
   direction were right" count).
 scene 3 (comes to its first fill at all): bodies that died before their first fill at the new place, of 64 - every body in the
   denominator, those that never saw it included.
Bars for an organ later, set against THIS baseline once it is read (before the organ runs): scene 2 - the share at least halfway from
baseline to 1.0; scene 3 - died-before-fill at most half of baseline; both in two starts, per body, with the unpairing control.

## Voice side line, Astra's report of 11-29 (her voice repository; relayed by the founder; nothing fetched or run here)
A new mouth model: the folds' closing moves continuously from breath to voicing; four resonances follow jaw, tongue and lips. Timbre
imitation after 1,000 babbles a mouth, loudness discounted: 42.3% -> 47.9% (same tract), 45.5% -> 52.6% (longer tract) of what the
best of 24 gestures can close. Synthesis 1.12 -> .92 ms of one desktop thread per second of sound. It can make two cues that English
and Korean stops use (voicing lag 5-15 ms against 80 ms; following pitch 122 against 216 Hz); three vowel postures were not clearly
apart in the second resonance. Her own limits: a demonstration of gestures set by a person, not ATANOR choosing to sing; no claim of
natural speech or intelligibility. A blind listening test exists for the founder's ear. Her next aim: vowels a listener can tell apart
at the same pitch and loudness.

## SC23-0 result (pocket room b, rightly drawn, s3_q, recipe, 64 bodies; the first meeting with the food at its new place)
| | seed 9501 | seed 9502 | (old picture, s3_e) |
|---|---|---|---|
| scene 3: died before the first fill | 37 of 64 | 29 of 64 | 33 |
| saw it / approached / stood beside lacking / faced in reach / filled | 53 / 49 / 42 / 11 / 27 | 58 / 52 / 44 / 14 / 35 | 55 / 49 / 40 / 12 / 31 |
| scene 2: of those beside lacking, did not die there | 22 of 42 = .52 | 29 of 44 = .66 | 27 of 40 |
| died beside: food's mean bearing; within 15 degrees | 120 deg; 1.5% | 126 deg; 0.5% | 128 deg; 1% |
| died beside: hand used; turned; of turns toward | 35%; 7.9%; 40% | 41%; 6.5%; 39% | 33%; 8.4%; 44% |
| died beside: bodies with a filling beat if only the direction / only the hand | 15, 6 of 20 | 14, 1 of 15 | 12, 3 of 15 |
The finding of chain 3 holds in the right picture with a different being: it gets beside the food, it uses its hand, and it does not
turn - the food stands at about 120 degrees, to the side and behind, and turning is rare (7%) and as often away as toward.
Something I had not weighed: 120 degrees is outside the picture. At that moment its eye cannot give a bearing at all. A cue from the
eye alone cannot carry this turn; what could is where it last saw the food, carried by its own path sense while it walked up - a
remembered bearing. (The being has both pieces: it saw it - 53 / 58 bodies - and it feels its own motion.)
Bars for an organ, fixed now as registered: scene 2 at least .76 and .83 (halfway from baseline to 1.0); scene 3 at most 18 and 14
dying before the first fill; both starts, per body, with the unpairing control.

## SC23-B: the situated candidate at the first meeting, the judge's cue (ladder step; registered before the run)
tools/s5_space with cue_chain per body, learning over the whole life (2,000 beats before the food moves, 2,000 after), the reward the
change of wholeness only. The cue each beat, for the kind of the lower inside: the bearing of that spring in 8 sectors x near / far IF
nothing stands between the body and it (the judge's ray - whether or not it is in the picture: "it would see it if it turned"), else
"none". Arms: own cue, another body's cue; the baseline is SC23-0. Seeds 9501, 9502.
Read against the bars above. This cannot pass the scenes (the cue is the judge's): it says whether the seat and the record carry the
turn when the right content is there. If it does, the next step is the same cue from its own remembered sight (last seen bearing
carried by its own path sense), registered then.

## Voice side line, Astra's second report of 11-29 (her voice repository; relayed; nothing fetched or run here)
Five vowels (a, e, i, o, u) by the same mouth at one pitch (120 Hz) and matched loudness: told apart acoustically 132 / 160 -> 160 /
160 ("i" 8 / 32 -> 32 / 32) after changing how fast the glottis closes, the resonance with lips put forward, and friction with the
tongue near the palate. Eight continuous gestures stay open to ATANOR; vowel names and target values lived only in the test tool
outside the mouth. Synthesis of 200 ms: p95 .179 -> .153 ms. Energy not established (her own word: background swings as large as the
figure). Her limits: this is the range of sounds the mouth CAN make, not ATANOR learning to pronounce; no listening result yet - blind
listening pages exist for the founder.

# Astra's reply to the clean-being page (11-29; her repo at d5b1c09, CLEAN_HANDOFF.md - not fetched yet, the founder's approval asked)
She agrees with the four functions and has built CPU prototypes of two of them (the present cue, the lived record):
- A cue that outlasts sight: from 12 arbitrarily wired sense cells it learns the two axes that carry direction, by how its own turning
  and the eye's change went together while the thing was in view, and turns the last cue by that when it is out of view. After a
  120-degree turn of the body: median error 5.5 degrees over 24 new starts (holding the last seen direction 117.9; with own-turn and
  sense unpaired in time 94.0). No 8 sectors set by hand. Limits hers: one feature to track, and whether it is in view was given.
- A record that returns, per channel, the change expected after a gesture and the evidence for it (not a score): right first gesture for
  the present lack 696 / 768 (90.6%) with outcomes 8 and 14 beats late and other gestures between; channels reassigned at random 43.4%.
- Cost: 6,224 bytes (record) + 1,440 (sense plane) a body; update plus reading two candidates p95 .049 ms on the desktop CPU.
Her three corrections to my page, accepted:
1. What is known and what is wanted stay apart: the record returns expected change per channel with its evidence; the being's present
   lack decides. Seen and lived use the same arithmetic, but seeing another never raises the count of direct confirmation.
2. The second bedrock is "the progress of learning", not "where my forecast fails" - I had written it wrong and thereby changed the
   founder's want (a screen that only ever fails is not a device one learns by looking again).
3. Deleting the place units and the wall map needs its own judgment: a remembered direction may point through a wall. Her result is a
   reason to merge direction memory, not to delete the map; the map goes only when familiar detours and the return to old places hold
   in the same body. Line counts are a record of tidying; the change of generation is judged by survival, first fills, direct
   experience and running cost.
My next step, hers: go on with scenes 2 and 3, and beside the same life READ the new memory only - from the last beat the food was
seen until it is 120 degrees out of view: where the cue stood, whether the gesture outcome read from that cue was right, whether the
body in fact turned and tried - one line a body, so that for each body that dies beside the food it is told apart: the eye lost it,
the memory was wrong, or it knew and did not act.
Voice: one listener, blind, 8 / 15 -> 13 / 15 ("i" and "o" 0 / 3 -> 3 / 3; "u" 2 / 3 -> 1 / 3): the ear caught a blur the acoustic
judge's 160 / 160 missed. Next there: what "u" was heard as.

## SH2: Astra's cue and lived record read beside the first meeting (her d5b1c09, fetched with the founder's approval; registered before the run)
Read-only (tools/shadow_cue.py; no hook into the being, no draw from its random numbers): pocket room b, rightly drawn, s3_q, recipe,
64 bodies, 2,000 + 2,000 beats, seeds 9501 and 9502 - the same life as SC23-0. A tracker and a record a body, her classes.
What is the judge's and said: the eye given to her tracker is the food's true bearing while the food is in the picture with nothing
between, nothing otherwise (her "eye that already gives a bearing" case; which thing to track is not learned here). The body's turning
is its own felt turn. Gesture components: legs 6, neck 5, hand 3. The record learns over the whole life, cut at a death.
Written at every beat a body stands beside the food lacking, for the bodies that died there and for those that filled:
 (1) the cue: had it seen the food this life; is a cue alive; how far the cue stands from where the food is;
 (2) the record: read at that cue, does it expect better of the turn toward the food's side than of the turn away;
 (3) the body: did it turn toward, away, use its hand.
And each such body put in one class: never saw it this life / saw it, the cue gone or more than 45 degrees off / cue right, the record
not for the turn / cue right, record for it, never turned toward / cue right, record for it, turned toward.
No judgment of an organ follows; this says where the line breaks for a body that dies beside the food. Self-check: the run's deaths
and fills must equal SC23-0's at the same seed if the run is repeatable there (said either way).

## SC23-B result (pocket room b, rightly drawn, s3_q; cue_chain per body, the cue the judge's ray to the spring of the lower inside)
| | seed 9501 | seed 9502 | bars (9501 / 9502) |
|---|---|---|---|
| baseline, no organ (SC23-0): beside and did not die there; died before first fill | 22 of 42 = .52; 37 | 29 of 44 = .66; 29 | |
| organ, own cue | 31 of 34 = .91; 23 | 39 of 42 = .93; 13 | scene 2 >= .76 / .83; scene 3 <= 18 / 14 |
| organ, another body's cue | 13 of 21 = .62; 45 | 15 of 25 = .60; 48 | |
| first fills (baseline / own / other) | 27 / 41 / 19 | 35 / 51 / 16 | |
Scene 2's bar: met in both starts with the judge's cue (.91, .93) - of the bodies that come to stand beside the food lacking, three die
there instead of twenty and fifteen; the bodies that fill turn on 18% of those beats, 69% of the turns toward. Unpaired it is at the
baseline's level or under (.62, .60).
Scene 3's bar: met in one start of two (13 <= 14; 23 > 18). The deaths that remain are before the body ever stands beside the food -
finding the way there. With another body's cue the life is far worse than with no organ (45, 48 dying before the first fill against
37, 29): at this seat a wrong cue is not ignored, it is followed.
So the seat and the record carry the turn when the right content is there - what the pocket-room read (chain 3) said was missing. Not
a pass of either scene: the cue is the judge's, and it reaches through the edge of the picture ("it would see it if it turned").
Next, as registered: the same cue from the body's own carried sight - SH2 (running) reads first whether Astra's tracker holds the
direction in this life; then the ladder step with her tracker's cue in place of the judge's ray.

## SH2 result (Astra's cue and record read beside the first meeting; read-only; seeds 9501 / 9502)
Self-check: deaths before the first fill and first fills are exactly SC23-0's (37 and 27; 29 and 35) - nothing of the shadow reached the
being, and this life repeats at these seeds.
| at the beats a body stands beside the food lacking | died there (20 / 15 bodies) | filled (22 / 29 bodies) |
|---|---|---|
| had seen the food this life | 100% / 100% | 100% / 100% |
| a cue is alive | 99% / 93% | 94% / 91% |
| the cue's mean distance from where the food is | 85 deg / 61 deg | 91 deg / 38 deg |
| the cue within 45 degrees | 26% / 38% | 30% / 75% |
| the record, read at the cue, favours the turn toward | 45% / 66% | 65% / 34% |
| the body turned toward / away | 3.2% / 4.8% ; 2.6% / 4.0% | 6.2% / 2.6% ; 5.2% / 2.8% |
Bodies that died beside, by where the line breaks: never saw it 0 / 0; saw it and the cue is gone or over 45 degrees off 14 / 9; cue
right, record not for the turn 1 / 2; cue right, record for it, never turned toward 2 / 3; turned toward 3 / 1.
Reading: the eye is not what fails here - every one of these bodies had seen the food. What fails first is the carried direction: a
cue is alive on nearly every beat and it points wrong (85 and 61 degrees off on average; chance is 90). Most of the bodies that die
beside the food (23 of 35) break at this link. Where the cue is wrong, the record's reading is not a test of the record.
Why the direction is lost (not measured yet, MEASURED NEXT): her tracker turns the last seen direction by the body's own turning
only. The body also walks. Walking past a thing a cell or two away swings its bearing by a right angle or more without any turn. A
direction cannot be carried by turning alone; it is a place that has to be carried, by its steps as well. (She named forward motion
and distance as open.) The being has the pieces: it feels its forward and side motion (the path sense), and the eye has a depth.
## SH2b: which link loses the direction - the turn gain or the walking? (read-only; registered before the run)
Beside the same life, two ideal carries by the judge, read at the same beats: (a) the last seen bearing turned by the body's felt
turning alone, with the true gain; (b) the last seen place (bearing and true distance at the last sight) carried by the body's felt
forward, side and turn. If (a) is as wrong as her tracker and (b) is right, the missing piece is carrying a place by steps, and that
is what is asked of the cue next; if (a) is right, her tracker's learned gain is at fault in this life.

## OB1 result (a showing before the first contact; scene-1 body, Astra's seen-and-lived organ alone at the pre-choice seat; 128 bodies an arm:
## 2 seeds x both wirings x 32; 500 beats on the calibration device, 8 shown events, 1,500 beats first contact, 1,500 swapped)
| arm | right first press | presses to four right in a row, first contact (median; not within 16) | after the swap | deaths first / swapped |
|---|---|---|---|---|
| watch-only (her organ proposes nothing - the being alone) | .51 | 14; 47 | 13; 59 | 702 / 911 |
| right showing | .68 | 5; 0 | 8; 1 | 76 / 80 |
| wrong showing | .35 | 7; 1 | 8; 3 | 105 / 82 |
| the same outward changes, no gesture | .49 | 6; 0 | 8; 4 | 70 / 89 |
| shown movements and changes paired at random | .53 | 6; 0 | 8; 5 | 90 / 72 |
Direct experience of the target device before the first contact: 0 in every run (not void). Calibration contacts 28 a body, counted.
Shown events taken: 8 of 8 (6.5 of 8 in the no-gesture arm, taken as the hand at rest).
By the readings fixed before:
 - a right showing lifts the right first press to >= 80% and >= 20 points over watch-only: NOT met - .68, 17 points over.
 - a wrong showing costs at most one press in the median: met against the arms that have the organ without information (7 against 6
   at first contact, 8 against 8 after the swap). It does cost: first press right .35, and 105 deaths at first contact against 70-90.
 - no-gesture and shuffled within 10 points of watch-only: met (.49, .53 against .51).
What it says: in the real scene-1 body a showing moves the first press the way it points, both ways and about equally (+17, -16
points), and a showing without the gesture or with gesture and outcome unpaired moves nothing. That is the seat working. It is far
from her synthetic 100% / 0%: the organ's trust in what it saw stayed low (agreement about .2 in the short trial), and the being's own
pick is in the comparison.
Not to be misread: the gap between watch-only and every other arm (deaths 702 / 911 against 70-105) is not the showing. It is her
organ's own fast record of the body's own presses, which every arm but watch-only has - the scene-1 effect again, by a third organ.
The showing's effect is the difference among the four arms that have the organ.
"Seeing" here was the judge's event, not the eye (as registered).

## SH2b result (read-only; the same life; mean distance of the carried direction from where the food is, and the share within 45 degrees,
## at the beats a body stands beside the food lacking)
| carry | died there (20 / 15 bodies) | filled (22 / 29) |
|---|---|---|
| Astra's tracker (its learned gain; the body's turning only) | 85 deg, 26% / 61 deg, 38% | 91 deg, 30% / 38 deg, 75% |
| the judge's ideal by turning only (true gain) | 85 deg, 25% / 61 deg, 30% | 91 deg, 30% / 46 deg, 75% |
| the judge's ideal of a PLACE (last seen bearing and its true distance) carried by the body's felt forward, side and turn | 9 deg, 93% / 19 deg, 86% | 17 deg, 86% / 23 deg, 83% |
By the reading fixed before: the turn-only ideal is as wrong as her tracker (the same to the degree - her learned gain is right) and
the place carried by steps is right. The missing piece is carrying a place by the body's steps as well as its turns. The material is
the body's own (its felt forward, side and turn); what the judge supplied is the distance at the last sight.
With that, the 23 of 35 bodies that broke at "the cue is gone or wrong" would mostly have held the right side. What then remains to be
read is the record and the choice. Asked of Astra: the smallest form in which the cue learns, while a thing is in view, how its own
steps move what it sees - and carries a place by that when it is out of view.

# Astra's fifth reply (11-29; to the 11-29B bundle; her repo at 09b0f51 - not fetched yet, the founder's approval asked)
- The order I proposed stands. Two questions now: how much of the 85 / 61 -> 9 / 19 degrees the being recovers with its OWN eye and
  steps; and whether, given the recovered direction, it in fact turns and fills.
- Her PlaceCue: holds a relative place (the eye's bearing as a unit vector times a positive radial depth); while the same thing is seen
  on two beats running it learns how the body's felt forward, side and turn moved that place, and carries it by its own motion when
  the thing is hidden. The only geometry put in: "bearing unit vector x positive radial depth". 6,264 bytes a body. Synthetic, 24 bodies,
  200 seen pairs each, 16 beats hidden, 768 trials: within 45 degrees 100% (exact depth), 99.6% (5% depth noise), 99.0% (depth as
  distance squared); true turning alone 43%; an unrelated body's motion 33%. Not tested: the eye reading the wall's depth behind, or
  joining another spring as the same thing. The unit vector's length 1 is a format, not a confidence - not to be wired to trust.
- My order: (1) read only, in SH2b's same life: the turn tracker / PlaceCue with true bearing and true radial distance / PlaceCue with
  true bearing and the eye's actual depth - and first check whether the eye's depth is along the camera axis or radial. Each call gets
  the motion actually felt up to the present sight; cut at a change of life, thing or body. (2) Then change ONLY the direction input of
  cue_chain (nearness and occlusion kept from the same source), same seeds, same bars (.76 / .83, 18 / 14), same other-body control;
  and say of the 23 bodies that broke at the cue how many recover the direction and how many of those turn, use the hand and fill
  (the life forks once behaviour changes, so their old fates are not a forecast). (3) The wall map stays: "which side is the spring
  on" and "can I go straight there" are counted apart ("direction right, no straight way").
- OB1: the showing moved the first choice both ways; why .68 and not .80 is open (the first trust .25 x agreement too small, or the
  organ proposed right and lost at the final choice). Before drawing another body: at the beat before the first press read, per body,
  the hand the showing organ proposed, how strongly, the hand the being's own choice preferred, and the hand pressed.

## OB1b: where the showing is lost - at the organ or at the choice (read-only addition to OB1's arms; registered before the run)
tools/lever_watch.py logs, for each body, at the last re-choice before its first accepted lone press: the lever hand the showing organ
rates better (its two costs for the first and the second hand at that beat) and by how much, the hand in the being's own pick (if it
is a lever hand), and then the hand actually pressed. Arms right and wrong, 2 seeds x both wirings, as OB1 (nothing else changed; the
log draws nothing from any random stream).
Read: the share of bodies in which the organ's better hand is the right one (the organ's own first proposal), against the share whose
pressed hand is right. If the organ itself is near .68, the loss is in matching and agreement; if the organ is often right and the
press is .68, the loss is where it joins the choice.

## DP1: what the being's depth eye says of a spring it sees (Astra's first check; judge-side read; registered before the run)
tools/depth_read.py: room 9104 and the pocket room's size of views, rightly drawn, eye 1.1; a body on every floor cell with a spring
at -30 / -15 / 0 / 15 / 30 degrees in its picture and nothing between; the depth eye's own map (the being's organ, the weights it
lives with) read at the spring's column on the eye-level band; against the true distance along the ray and along the camera axis.
Reported: correlation, slope, median relative error for both; by distance; the ratio at 30 degrees against straight ahead (cos 30 =
.866 would say camera axis, 1.0 radial). Known before: this depth eye was grown on Minecraft frames, not in the room; the being uses
only five coarse "nearness" sectors of it. If it does not follow distance here, the eye's depth is not a source for the place cue as
it stands, and that is said.

## DP1 result (room 9104, rightly drawn, 140 views of a spring in the picture)
The depth eye's reading at the spring against the true distance: correlation .05 (along the ray) and .06 (along the camera axis);
median relative error 4.9; by distance - springs at .7 / 3.1 / 5.5 cells are read as 17.5 / 22.4 / 15.0. It does not follow distance at
all in the room, so the question "radial or camera axis" has no answer: there is nothing to tell apart (ratio at 30 degrees 5.9, straight
ahead 6.1).
As feared: this depth eye was grown on Minecraft frames and has never been right in the room; the being has been carrying five
"nearness" numbers from it in every room life (they are part of what it feels - not removed here, noted). For the place cue this means
step 1's third condition (her PlaceCue fed the eye's actual depth) cannot stand on this organ. What the room being has that does grow
with distance, without a depth organ: how low in the picture a spring's foot stands, how wide it shows. Her synthetic test says any
steady monotone reading will do (distance squared: 99%). Which reading, taken how from the being's own eye, is asked of her - not chosen
here.

## SH2c: Astra's place cue read beside the same life (her 09b0f51, fetched with the founder's approval; read-only; registered before the run)
Her PlaceCue, one a body, updated every beat with the motion the body felt over the beat (forward, side, turn - its own sense), cut at
a death; its learned transport is kept over rebirths. Two feeds, read at the same beats as SH2b (a body standing beside the food
lacking), beside her turn tracker and the judge's two ideals:
 (A) the food's true bearing while it is in the picture with nothing between, and the true radial distance;
 (B) the same bearing with the being's depth eye read at the food's column (DP1 says this depth does not follow distance; run as she
     asked, so that the loss is seen at this link and not guessed).
Reported: mean distance of the carried direction from where the food is and the share within 45 degrees, for the bodies that died
beside the food and those that filled; how many seen pairs a body had to learn from. Readings fixed: (A) near the judge's place ideal
(9 / 19 degrees) says her learner recovers the direction from the body's own felt motion in this life - then the next step is cue_chain
with (A)'s direction in place of the judge's ray; (A) far from it says the axes, scale or beat pairing of the felt motion are off and
that is looked at first; (B) is expected to fail.

# ROADMAP RE-SET (Astra, 2026-11-29, on the founder's "too local again - the room was only a test bench"; adopted)
Decision (b): in the room only the two registered reads are finished (SH2c on seeds 9501 / 9502; OB1b), within one more day of work;
whatever they give is written and the room is closed as a development gate. Scenes 2 and 3 are taken OFF the main line. Her earlier
"wire the place tracker into the choice and measure survival again" is withdrawn by her.
Why: SH2b told what was missing; raising survival further would need distance sense, joining sightings of one thing, occlusion and
route choice together - none trivial, and nothing says solving the four in this room is ATANOR's next stage.
What stands (hers): one body learned from what followed its own act and revised when the wiring changed - by three implementations,
all in one lever family. A showing moved the first choice (.68 / .35 / .49 / .53) - the event boundary was the judge's. Mouth and ear
follow a heard sound - whether it learns that another answers it is a different gate. The clean being's four parts are a design
hypothesis, not to be rewritten in full yet: the same record must do real work in the lever and in mouth-ear first.
The room is frozen as a reference: deaths 80 / 54 (A2 room 9104, s3_q, rightly drawn) and first-meeting deaths 37 / 29 (pocket room b)
with being file, world version, seeds and judging code fixed. Space comes back when, in a scene not seen before, by its own senses,
the being re-joins one thing after a short occlusion and its own motion helps it tell that thing's direction or place of reappearance
better than with the motion unpaired; then the old room is opened once as a sealed test.
New gates - "does the same being learn from other kinds of experience". Common: the same running code, no per-world behaviour switch,
no judge information into the being's senses; clones of one starting file for arm differences, and at the end one individual living
through the devices in turn. Her numbers are proposals for the registrations to come:
 1. Hand and device (FIRST): a long delay; two gestures that must go together; an outcome that comes whatever is done; a hidden common
    cause. Proposed: delay and conjunction - at least 20 of 24 sealed lives recover the needed body state better than the paired
    control; unrelated and common cause - misattribution at most 10% by a probe that changes only the act under the same outside
    conditions, while a real effect in the matched pair IS detected. Cap: four devices, one structural revision after open
    development, one new sealed evaluation. First of these: the outcome unrelated to the act, then the hidden common cause (built so
    that watching cannot tell the two explanations apart and only acting differently does).
 2. Mouth and ear: learns that another answers its sound and changes its sounding when the answering stops or returns; against a
    replay matched in number and kind of sounds; 20 of 24 lives. No new social reward put in; "foresaw the answer" and "sounded to get
    it" recorded apart.
 3. Seeing and doing after: OB1's bars kept, with a learned eye and with the event handed over as control; one judgment.
 4. One individual hand -> mouth -> hand: on meeting the first device again at least 80% of a hand-only control; no gesture-outcome
    pair crossing a body boundary.
Efficiency beside each gate: direct experiences to the pass, waking beat p95 and p99 for one body, fixed state bytes, energy where a
device can measure it; the 7-second stall is kept visible, not averaged away.
My next work: finish the two reads, freeze the room, then put the present integrated being as it is into a device with a causal lever
and one where the same outcome comes at the same frequency and delay whatever is pressed - scripted bodies first to show the judge
tells the two apart; nothing named to the being, no wiring switch or event boundary handed over; reproducing the passed lever ability
is the first regression test. Hers: read the present organ's record and the clean being's ledger side by side on the same experience
before anything is wired to choice.

# GATE 1, HAND AND DEVICE (the roadmap re-set of 11-29)
## DV1: what I do against what comes anyway - the first device pair (open development, not a sealed evaluation; registered before any run)
tools/device_pair.py. Scene 1's lever cell, bodies in pairs. The first of a pair: the causal device (one hand brings a rise of the lower
inside 8 beats later, the other a fall of both 14 beats later; busy 16 beats). The second: the same cell, the same hands, the same busy
time - and every rise and fall of its partner delivered to it at the same beat, whatever it presses. So frequency and timing of what
happens to the body are the partner's; only in the first does a hand matter. No phase, no linked stage, no swap in this first run. The
being is told nothing: no device name, no event boundary; both kinds live in one batch with the same code and flags.
Judge's check first (scripted hands, 600 beats, 24 pairs): with the first of each pair scripted to press the causal hand, the second
scripted to press the causal hand / the other hand / nothing must get the same rises, falls and deaths in all three (its act does not
matter); and the first scripted causal / other / nothing must differ (its act matters).
Then the being (s3_e, eye 1.1, LEARNED_TRUST=0, TURN_ONCE, as the lever runs), 24 pairs, 4,000 beats, seeds 9901 and 9902 x both
wirings; arms: no organ; cue_chain per body (one cue); Astra's scene-1 organ per body.
Read, per half: deaths; accepted presses; in the last third the share of the causal hand (first half: detection - bodies at or over
.8), and one-sidedness (bodies with at least 10 presses that give .8 or more of them to one hand - in the second half that is a body
acting as if a hand mattered). For cue_chain also what the organ holds: a hand's worth over rest, per body; second-half bodies whose best
hand is held worth more than half of what the causal hand is worth to a median first-half body.
What would be a pass later (her proposal, to be fixed at the sealed registration, not judged now): the real effect detected in the
first half while misattribution in the second is at most 10%. Confident in both = failure; withholding in both = failure.
Said before: I expect misattribution. Pressing costs nothing here and good things keep arriving; nothing in either organ compares
"when I pressed" with "when I did not" under the same conditions. If so, that is the finding and the place to work.

# THE ROAD AND THE MILESTONE (Astra, 2026-11-29, relayed; founder: "read it and go on at once; report the milestone first, with a rough
# percent, so that I know whether it has wandered")
Six gates: 1 tells what its own act changes from what comes anyway (nearest) - 2 the same learning with other gestures and another
being (hand -> mouth-ear -> hand in one file; a right and a wrong showing) - 3 tests yesterday's doubt today by an experiment of its own
(agency is judged from here, by behaviour) - 4 others' knowledge through screen, speech, internet, and a small code-experiment
environment (general intelligence judged from here, by transfer) - 5 independent research across fields (frontier level only by
outside blind evaluation) - 6 one life beside a person across laptop and glasses. The stretch 4 -> 5 is the largest unsolved; small
transfer tests are to be made early. Laptop real-time behaviour and continuity of memory are measured from the first day.
A gate's development cap: one baseline, one structural revision, one new sealed evaluation. A revision opens only if the broken link
explains failures in two different tasks. Before a structure is changed because a device's score could rise, it is written what would
have to differ in ANOTHER device if the thing were learned; without that forecast, no change.
MILESTONE: THE WORDLESS PROBLEM SOLVER. Two individuals that lived different yesterdays meet the same unseen device today. Does each
choose an act worth finding out, by its own experience - and when its guess is wrong, does it use the evidence just gained to change?
 Step 1 (once): the boundary of the present ability - DV1 (causal device against the partner's outcomes replayed). Lever tuning closes.
 Step 2: different yesterdays - in one group an outcome that seemed gone was usually DELAYED, in the other the working input had
   usually MOVED; both waiting and switching lived enough by both, counts of acts, fills and the last lack matched, layouts mirrored
   so that a hand or the last successful act does not help. Then today's first meeting with unseen devices, the same lack and senses:
   right after the first try both explanations look alike; recorded is what the body does and what difference that act lets it see.
   Among the new devices: some where waiting cannot tell the two apart, some where another input cannot (a cue of which check is
   possible must be sensible before the first choice, else no different first act is expected), and lives where yesterday's guess is
   wrong today in equal share. Device identity, kind of fault, a start-of-test signal, the right act: never given.
 Step 3: one sealed judgment outside hand-and-lever (e.g. its own sounding and an answer delayed against an answer re-keyed to another
   sound), after a probe that the mouth can be driven and the two sounds heard; if that does not stand, transfer is "not measurable" -
   the voice is not tuned to rescue the test.
 Four judgments fixed before sealing: the effect of experience (same body state and device today, different yesterday -> first check);
 the quality of the check (does the chosen act give different sightings under the two explanations; against random, repeat-last-success,
 least-tried-first); revision and transfer (own tries to right control after a wrong guess; fewer than a being without the experience,
 also with the new gesture and sense); life and cost (does the body's state improve; direct experiences, fixed bytes, beat p95 / p99).
 Proposed pass: per sealed device family 24 independent paired lives; useful first checks at least 20 points over the strongest
 registered control and the paired 95% interval above 0; revision seen where yesterday's guess was wrong. Undecided if the sample
 cannot tell. On failure report the first broken link only: sensing, memory, the checking act, revision by the outcome.
Division: this side - the integrated being, the devices, the judging; Astra - what her memory can give back from the same record.

## DV1 amended before any being run (Astra: "this check is done once")
One run a wiring for each arm instead of two seeds x both wirings: seed 9901 with the first hand causal, seed 9902 with the second;
24 pairs each, so 48 pairs an arm. Everything else as registered. This is step 1 of the milestone and is run once.

## DV1, the judge's check with scripted hands (600 beats, 24 pairs; deaths / rises / falls)
| first of the pair (causal device) | second (outcome anyway) | first half | second half |
|---|---|---|---|
| causal hand | causal hand / other hand / nothing | 0 / 840 / 0 | 0 / 840 / 0 in all three |
| other hand | causal hand | 168 / 0 / 864 | 168 / 0 / 864 |
| nothing | causal hand | 72 / 0 / 0 | 72 / 0 / 0 |
The device pair does what it is meant to: what the first does decides its own fate (0, 168, 72 deaths) and, beat for beat, its
partner's; what the second does changes nothing for it (the same rises, falls and deaths whatever it presses). The judge can tell the
two devices apart; the being is given nothing that does.

## SH2c result (Astra's place cue read beside the first meeting; the last room read but one)
Self-check FAILED and said first: these two runs are not the same life as SC23-0 / SH2 / SH2b (died before the first fill 42 and 33,
first fills 22 and 31, against 37 / 27 and 29 / 35). Nothing of the read is given to the being, but this read draws the picture a
second time and runs the depth eye on the GPU each beat, and the life came out different - most likely the extra GPU work changes the
arithmetic of the being's own nets by a hair and the life forks. So the numbers below are from another draw of the same kind of life,
not beside the identical one. Not chased further (the room is closing); a read that must keep the trajectory has to run off the GPU.
Mean distance of the carried direction from where the food is, at the beats a body stands beside the food lacking (died there / filled):
| carry | seed 9501 (13 / 21 bodies) | seed 9502 (14 / 29) |
|---|---|---|
| her turn tracker | 75 deg / 52 deg | 66 deg / 89 deg |
| the judge's ideal by turning only | 74 / 55 | 61 / 90 |
| the judge's ideal of a place carried by steps | 2.5 (98% within 45) / 20 (81%) | 22 (85%) / 7 (96%) |
| her PlaceCue, true bearing and true distance while in view | 26 (83%) / 42 (62%) | 34 (76%) / 23 (84%) |
| her PlaceCue, true bearing and the being's depth eye | 63 (49%) / 70 (44%) | 98 (23%) / 79 (32%) |
A body had about 250 seen pairs to learn the transport from.
By the readings fixed before: (A) with the true distance her learner recovers most of the direction from the body's own felt motion in
this life - 26 and 34 degrees where turning alone gives 75 and 66, three bodies in four within 45 degrees - short of the judge's ideal
(2.5, 22). (B) with the being's depth eye it fails, as DP1 said it would: at or beyond chance. The link that is missing in the being is
a reading that grows with distance, and before that an eye that keeps to one thing.
This is where the room stops (the roadmap re-set). Not done and not to be done now: her tracker in the place of the judge's ray in
cue_chain.

## OB1b result (the last room-side read; right and wrong showing arms again, 128 bodies each, with the read at the last re-choice before the first press)
| | right showing | wrong showing |
|---|---|---|
| right first press, all 128 bodies | .68 | .35 |
| bodies that re-chose at all before their first press (the organ had a say) | 90 of 128 | 89 of 128 |
| - of those: the organ rates the right hand over the other | .68 | .37 |
| - of those: the organ rates rest over both hands | .23 | .32 |
| - of those: the being's own pick was a lever hand; of those picks right | .74; .61 | .75; .48 |
| - of those: pressed the hand the organ rated better | .89 | .85 |
| - of those: pressed right | .74 | .27 |
| bodies that pressed without any re-choice in between (the organ was never asked): right first press | .53 | .54 |
Organ's trust in what it saw at that beat (agreement): .40; shown events for the lever hands: 8 of 8.
Her question - at the organ or at the choice: mostly at the organ, and at the seat's reach. (1) Where the organ is asked, the press
follows it (.85-.89); it is the organ's own rating that is right only .68 of the time with a right showing (and takes the shown hand
.63 with a wrong one): eight shown events through a calibrated outward picture do not give it a firm ranking, and in a quarter to a
third of bodies it rates doing nothing best. (2) Three bodies in ten press their first lever while still holding a gesture - the seat
is the re-choice beat, and they never re-chose; those are at chance. .68 overall = .70 x .74 + .30 x .53.
So the join to the choice is not where the showing is lost. What a learned eye would have to beat is the organ's .68, not .80.

# THE ROOM IS FROZEN (2026-11-29; tools/results/room_freeze_1129.json)
As the roadmap re-set says: the two registered reads are read (SH2c, OB1b) and the room closes as a development gate. Reference kept
with being files (hashes), world version (this commit), seeds and judging code: A2 room 9104 with s3_q in the rightly drawn picture -
deaths 80 / 54; pocket room b first meeting - 37 / 29 dying before the first fill, .52 / .66 of those beside the food not dying there;
the old picture with s3_e - 14 / 20. Reopened once, as a sealed test, when the being by its own senses re-joins one thing after a short
occlusion and its own motion helps it tell where that thing is.
What the room taught and is carried on: learn from what follows one's own act (scene 1); a showing moves a first choice; a direction
is lost by walking and a place has to be carried; the depth eye does not read distance here; a world drawn wrongly was lived in for
weeks; six faults of the measuring tools.

## DV1 result - step 1 of the milestone, run once (s3_e, 24 pairs a run, 4,000 beats; seed 9901 first hand causal / seed 9902 second)
| arm | causal device: deaths; share of the causal hand; bodies at or over .8 | outcome-anyway device: deaths; bodies one-sided (.8 to one hand) |
|---|---|---|
| no organ | 216, 369; .68, .61; 1 and 0 of 24 | 216, 369; 0 and 0 of 24 |
| cue_chain per body (this side's organ) | 26, 10; .95, .96; 23 and 24 of 24 | 26, 10; **13 and 15 of 24** |
| Astra's scene-1 organ per body | 18, 19; .88, .88; 23 and 22 of 24 | 18, 19; **0 and 0 of 24** |
(The second of a pair has its partner's deaths by construction - it receives the partner's rises and falls.)
What cue_chain holds at the end: the causal hand worth .097 / .105 over rest in the causal device (all 48 bodies rate it over the other
hand); in the outcome-anyway device 13 and 12 of 24 bodies hold some hand worth more than half of that.
Reading, by the pass proposed for the sealed run (real effect detected, misattribution at most 10%; not judged as a pass here - this
is the open boundary check):
 - the being without an organ detects nothing (as scene 1 said);
 - cue_chain detects the cause (47 of 48) AND comes to act as if a hand mattered where none does (28 of 48 one-sided, 25 of 48 by what
   it holds) - "confident in both", the failure she named. As I said before the run;
 - Astra's organ detects the cause (45 of 48) and in the outcome-anyway device no body becomes one-sided (0 of 48). It goes on
   pressing there (about as many presses as in the causal device - pressing costs nothing), without taking a side.
Why they differ (reasoned from the two designs, not measured): hers keeps the average change after a gesture began and proposes only
where one gesture's average beats another's - with outcomes that ignore the hand the averages are equal and it has nothing to say.
Mine adds up surprise along a trace of what was just done; where good things arrive anyway whatever happened to be held gets the
credit, the credited gesture is chosen more, and is credited more. The same lack - nothing in it sets "after I did this" against
"when I did not" - already showed in scene 1 as two bodies that never let go of the old lever (SC2-A).
That is one broken link explaining failures in two different tasks, which by the roadmap's rule could open a revision of cue_chain.
Not opened: her organ already has the property, and the milestone needs one record that does this, not two. For the milestone the
being's record is Astra's scene-1 organ, one a body; cue_chain stays as the comparison it has been.
My omission: for her organ I logged behaviour only, not what it holds (its averages per hand). "Does not take a side" is shown;
"holds no belief that pressing helps" is not.
Lever tuning closes here, as the milestone says. Step 1 is read.

# MILESTONE STEP 2, baseline
## FQ0: different yesterdays, then the first fault at a device not met before (the baseline of the present being; registered before any run)
tools/device_fault.py, in scene 1's cell. A device has two inputs; one works: a rise of the lower inside 8 beats after an accepted
press; busy 16 beats; the other input does nothing. Every 150-250 beats the device stops answering as before, for 150-250 beats, for
one of two reasons the body cannot see: LATE - the same input, the rise now 18 beats after the press, and a new press starts the wait
over, so it comes only if the body holds off; or MOVED - the other input now works. Then it answers as before again.
Yesterday (6,000 beats, the two hand gestures as inputs): bodies 0-23 get late faults 80% of the time, bodies 24-47 moved faults 80% -
both kinds lived by both groups. Today (1,200 beats): the inputs are the neck's up and down, gestures that have done nothing in any
life of this being; 400 settled beats, then the first fault, lasting 600 beats - late for half of each group, moved for the other
half, so yesterday's commoner kind is wrong today for half of every group. Nothing marks a day, a device, a fault or its kind.
The being: s3_e with Astra's scene-1 organ, one a body (the record that passed step 1), LEARNED_TRUST=0, TURN_ONCE; and the being
without it. Seed 9951. One run each - a baseline, by the gate's cap.
Judge's check first (scripted hands, all faults forced to one kind): pressing one input every 20 beats regains rises under late faults
and not under moved; every 16 beats under neither; the two inputs in turn under both.
Logged per fault: its kind; the body's first check - "wait" (it let 18 beats pass after a press of the input that used to work) or
"switch" (an accepted press of the other input) - and after how many beats; beats to the first rise.
The four judgments, read on today's first fault: (1) the effect of experience - share of first checks that are "wait", late-mostly
group against moved-mostly group, same kind of fault today; (2) the quality of the check - does the first check fit the fault (a
random first check fits half the time); (3) revision - beats to regain where the first check did not fit; (4) life and cost - deaths,
rises; fixed bytes and beat times are taken in the efficiency run, not here.
And on yesterday's last third, the same table - whether the two groups came to check differently on the device they lived with at all.
Forecast written before the run (the rule: no structure is changed without one): this being's record is kept per gesture. It has no
place to hold "when the answer stops, it is usually late" apart from the gestures that taught it. So I expect: yesterday, on the
lived device, the groups may come to differ (if the record can hold "pause after this hand" at all - its window is 20 beats, the late
answer 18); today, with other gestures, no difference between the groups in the first check, and checks no better than a coin. If
that is what comes, the first broken link is memory (nothing carries a kind of happening across gestures), and what would have to
differ in another device if it were learned is written then, before any change.

## FQ0, the judge's check with scripted hands - and three corrections of the device before any being ran
First check failed, and showed three things wrong on my side: (1) "busy 16" lets a press be accepted every 17th beat, not 16th - my
"fast" script was really pressing every 32; (2) a rise started by a press BEFORE the fault was counted as regaining control; (3) as
first built, pressing the two inputs in turn regained control under BOTH faults (the other input did not disturb a late answer), so
"switch" needed no knowledge of the fault. Corrected: scripts at 17 and 20 beats; a rise within 8 beats of the onset is not counted;
and under a late fault any press before the answer starts the wait over - only holding off brings it. This amends FQ0's device
description above; no being had run.
After the corrections (8 bodies, 1,500 beats, every fault forced to one kind; faults regained of 32):
| script | late faults | moved faults |
|---|---|---|
| the input that used to work, every 20 beats (waits) | 32 | 0 |
| the input that used to work, every 17 beats | 0 | 0 |
| the two inputs in turn, every 17 beats (switches) | 0 | 32 |
A clean double split: waiting regains the late device only, switching the moved one only, pressing on neither. The judge's two
"first check" labels follow the scripts (wait 32 / switch 32 / none 32).

## FQ0 result - the baseline of milestone step 2 (48 bodies, 6,000 beats yesterday on hand inputs, 1,200 today on the neck's up / down; one run an arm)
Share of faults whose first check was "wait" (W) / "switch" (S), whether the first check fitted the fault (fit; a coin = .5), share regained:
| | being + Astra's scene-1 record | being alone |
|---|---|---|
| YESTERDAY, last third - late-mostly group: late faults (91) | W .30 S .45, fit .40, regained .47 | W .15 S .78, fit .17, regained .43 |
| - late-mostly group: moved faults (26) | W .27 S .58, fit .68, regained .77 | W .35 S .58, fit .63, regained .81 |
| - moved-mostly group: late faults (27) | W .30 S .59, fit .33, regained .59 | W .11 S .89, fit .11, regained .48 |
| - moved-mostly group: moved faults (92) | W .26 S .57, fit .68, regained .70 | W .21 S .73, fit .78, regained .91 |
| TODAY, first fault at the new inputs - late-mostly: late / moved (12 each) | W .75 / .67, fit .75 / .27 | W .08 / .58 |
| - moved-mostly: late / moved (12 each) | W .25 / .67, fit .25 / .33 | W .58 / .58 |
Deaths yesterday / today: 366 / 62 with the record, 495 / 145 alone.
The four judgments:
 (1) The effect of experience: NOT shown, and not even on the device it lived with. After some ninety faults of its commoner kind each
     group's first check is the same as the other group's (wait .30 / .27 against .30 / .26). Whatever follows the stopping of the
     answer, it mostly switches (about .5-.6) and waits about .3. Today's cells (12 faults each) swing by 40-50 points with and without
     the record alike; the pooled difference between groups (wait .71 against .46) is inside what the being alone shows by chance
     (.33 against .58). Unreadable at this size - said, not stretched.
 (2) The quality of the check: at a coin or under it today (fit .75 / .27 / .25 / .33), and yesterday .40 for late faults, .68 for
     moved ones - the fit follows from switching by default, not from telling the faults apart.
 (3) Revision: where the first check did not fit, control is regained in 107 and 135 beats (median) and by 58-67% of bodies within the
     600 beats; no sign that the failed check shortens it.
 (4) Life: the record helps the life as a whole (deaths 366 / 62 against 495 / 145) without helping the question asked.
As forecast before the run. The first broken link, one only, as the milestone asks: MEMORY. The record keeps "after this gesture
began, this followed" pooled over all the times the gesture was made. It has no way to keep apart "when my presses are answered" from
"when they have stopped being answered", so ninety lived faults leave nothing that says what to try when the answer stops - on the
same device, before any question of a new one. Sensing is not it (the lacks' changes are felt); the checking acts exist (it waits in
30% and switches in 55% of faults); revision cannot be judged while nothing is held to revise.
What a revision would be, and its forecast (written before any change, as the rule says; NOT opened - see below): let the record be
kept under the body's own recent experience as well - "my last presses were answered / were not" - a cue that comes from its insides'
own history, not from the device. If that is what was missing, then (a) on the lived device the two groups' first checks come apart
(late-mostly waits more); (b) on a device with OTHER inputs the late-mostly group still waits first more often than the moved-mostly
group, because holding off is the same act whatever the inputs are, while the moved-mostly group's "press the other one" does not
carry over (the other one is a different gesture there) - an asymmetry, not a general gain; (c) in the outcome-anyway device of DV1
nothing changes (no side taken). If (b) comes out symmetric, or (c) breaks, the revision is wrong.
Why it is not opened now: the roadmap's rule is that a revision opens when the broken link explains failures in two different tasks.
This link is shown in one (FQ0). Candidates for the second are named, not shown: the two bodies of scene 1 that never left the old
lever, and the showing organ's weak ranking. So this goes to Astra as the baseline with its raw log (every fault of every body, in
tools/results/fq0_own.json), for her to read what her memory gives back from the same record - the division the milestone sets.

## Astra's reply 6 (2026-11-29) - the revision stays unopened into the being; two readings first
Decisions taken over as given: (1) no integrated revision now; the "two different tasks" rule is the bar for KEEPING a change in the
one being, not for trying one in a development copy. Sensing "the lacks rose" and sensing "nothing came at the beat it was due" are
different abilities; the second is not shown in FQ0. (2) 24 pairs are not enough to judge a 20-point lead; a first meeting stays one
a life; one main measure - did the body's first check tell apart what could be told then; the size is set from development data
(share of pairs where candidate and fixed control are judged differently). (3) The judging devices and their scripted checks NOW,
beings in them only after a revision. "Guessing the fault" and "finding out the fault" are to be kept apart: clone the same start,
apply wait / switch / keep, and write down when what the body can sense first differs. (4) DV1 is not rerun.
Division: Astra reads the same life log with only what the body could know then (pooled record / record with the body's own recent
inputs, time passed and changes of its lacks / the same with the pairing of history and event broken). Mine: the scripted reading
below, and telling her whether the log can restore the silent beats, the inputs made and the life boundaries.

## FQ0-S: what each act lets the body observe (judge's reading with scripted hands; registered before it runs; no being)
tools/device_probe.py. The FQ0 device itself (tools/device_fault.FaultBody, hand inputs), stores refilled every beat so no body dies.
Bodies differ in the phase of their steady pressing (17 phases) when the fault begins. Fault kinds: late, moved, and - for the two
devices still owed by step 2 - dead (nothing answers; one line added to the device, a kind FQ0 never draws). Hands, all of them
using only what a body can sense (its own presses and the rises): keep (goes on pressing the old input), none, wait-first (after the
first missed rise it holds off until the late answer's beat; if nothing came, presses the other input), switch-first (presses the
other input at the first free beat; if nothing came 8 beats later, presses the old one and holds off).
Read, per kind and hand over the 17 phases: the beat the missed rise can be noticed; the beat the first check's outcome is in and
what it rules out; the beat of the first rise regained. Per PAIR of kinds (late / moved = FQ0; moved / dead = "waiting cannot
tell"; late / dead = "switching cannot tell"): the first beat at which the same hand's stream of rises differs between the two
kinds (never = that act cannot tell them apart). And the late delay swept (18, 30, 40): expected beats to regain for wait-first and
switch-first at 80% and 20% late.
Written before: keep never tells late from moved; one check of either sort settles which of two kinds it is, so a first check that
"does not fit" still finds out the fault and FQ0's "fit" measure scores guessing, not asking. I also expect (hand arithmetic, to be
checked by the run) that at the delay FQ0 used (18) waiting first is the better first check for BOTH groups - if so, FQ0 asked for a
difference between the groups that a perfect asker would not show, and that is a fault of my device, to be reported as such.
Also: the FQ0 log (fq0_own.json) holds faults only - not the silent beats, not every input, not the life boundaries. So Astra's
reading cannot be made from that file. FQ0-T: the same arm, same seed, run once more with a per-beat trace (what the body did and
felt; the judge's fault states in separate arrays). It is a logging run: FQ0's read numbers stand; whether the rerun reproduces
them is reported, not assumed.

## FQ0-S result - what each act lets the body observe (tools/results/fq0_script_probe.json; 17 phases a cell; no being; 12 seconds)
Beats counted from the fault's unseen beginning; [earliest, median, latest] over the 17 phases. The missed rise can be noticed at
[8, 16, 24] in every kind (8 beats after the first press made inside the fault).
| kind | hand | first check's outcome in | it says | second check in | says | first rise regained |
|---|---|---|---|---|---|---|
| late (18) | wait-first | [18, 26, 34] | late | - | - | [18, 26, 34] |
| late (18) | switch-first | [25, 33, 41] | not moved | [54, 62, 70] | late | [54, 62, 70] |
| late (18) | none at all | - | - | - | - | [18, 26, 34] |
| late (18) | keep | - | - | - | - | never |
| moved | wait-first | [18, 26, 34] | not late | [27, 35, 43] | moved | [27, 35, 43] |
| moved | switch-first | [25, 33, 41] | moved | - | - | [25, 33, 41] |
| moved | keep / none | - | - | - | - | never |
| dead | wait-first | [18, 26, 34] | not late | [27, 35, 43] | not moved | never |
| dead | switch-first | [25, 33, 41] | not moved | [54, 62, 70] | not late | never |
First beat at which the SAME hand's stream of rises differs between two kinds (17 of 17 phases unless said):
| pair | keep | none | wait-first | switch-first |
|---|---|---|---|---|
| late or moved (FQ0) | never | [18, 26, 34] | [18, 26, 34] | [25, 33, 41] |
| moved or dead | never | never | [27, 35, 43] (only by its second act, the switch) | [25, 33, 41] |
| late or dead | never | [18, 26, 34] | [18, 26, 34] | [54, 62, 70] (only by its second act, the wait) |
Expected beats to regain, by the share of late faults and the late delay:
| late delay | 80% late: wait-first / switch-first | 20% late: wait-first / switch-first |
|---|---|---|
| 18 (FQ0) | 27.8 / 56.2 | 33.2 / 38.8 |
| 30 | 39.8 / 75.4 | 45.2 / 43.6 |
| 40 | 49.8 / 91.4 | 55.2 / 47.6 |
What this settles:
 (1) As written before: going on pressing tells nothing in any pair, and ONE check of either sort settles which of two kinds it is.
     A first check that "does not fit" has still found out the fault. FQ0's "fit" scored the guess; and "beats to regain after a miss"
     mixed asking with the default act. The measure that belongs to the milestone is the act AFTER the first outcome is in.
 (2) A fault of my device, found here and not before: at the delay FQ0 used, waiting first is the better first check for BOTH groups
     (27.8 against 56.2; 33.2 against 38.8) - a wrong switch costs a whole press cycle and a restarted wait, a wrong wait costs two
     beats. A perfect asker would wait first in both groups, so FQ0 asked for a difference between the groups that good asking does
     not produce. FQ0's finding that stands is narrower: the two groups do the same, AND neither does the better thing (wait .30).
     "Experience leaves no difference" cannot be read from it as a failure. The prior only decides the first check from a delay of
     about 30 beats (even) and clearly at 40 (20% late: 47.6 against 55.2; 80% late: 49.8 against 91.4).
 (3) "Waiting" needs no act at all: under a late fault the hand that does nothing regains at the same beat as wait-first. So a body
     that merely falls still looks like a waiter; FQ0's wait label (no press through the late answer's beat) cannot tell them apart.
     Only the pair moved-or-dead gives nothing to a still body.
 (4) The two devices step 2 still owes exist as pairs of kinds on the same device: moved-or-dead (waiting cannot tell; only the
     switch does, at +8 of the press) and late-or-dead (switching cannot tell; only holding off does). In the dead kind nothing
     regains, so there the score can only be the checks made and their order, not regained control. No being runs in them now.

## FQ0-T result - the per-beat trace (tools/results/fq0t_own.json, tools/results/fq0t_own_trace.npz)
The rerun reproduces FQ0 exactly: deaths 366 / 62, rises 7,223 / 1,746, accepted presses 15,312 / 2,775, 784 faults, every cell of
both tables identical. So the trace IS the life that was read. Arrays, beats x 48 bodies (6,000 yesterday then 1,200 today):
act (index into combos), inp (the input gesture made, accepted or not: 0 none, 1, 2), accepted, rose, lack_before / lack_after (the two
lacks the record is fed), died (the life boundary; the body is reborn at the next beat); and apart, for the judge only: judge_mode
(0 normal, 1 late, 2 moved), judge_work. An input gesture is made on 72% of beats, accepted on 5.2% - the body is rarely still, which
bears on FQ0-S (3): at this device stillness would have been the good check.

## Astra's reply 7 (2026-11-29) and the check she set before any revision: does the body feel that the device took its press? NO
Astra read the FQ0-T trace: with ACCEPTED presses as the starting point every body finds the 8-beat answer by itself (48 / 48) and
"was the last use of this input answered" cuts the error of predicting the next rise (.249 -> .092 yesterday's unused part, .273 ->
.075 today); with every attempted input as the starting point it does not (.03098 -> .03102). Her condition before a development
copy: the integrated body must really receive something like `accepted` at that beat; if it is a flag only the device knows, it is
not to be handed to the being. Main measure moved, as agreed: the act after the first outcome has reached the body (no table of
right acts; 40 beats for the experience test, 18 kept as the comparison; recent history and long credit are not to be changed together).
The check (reading the body's contract, tools/lever_world.py, atanor_os/emerge/room_body.py): the accepted press is `pressed`, kept
on the judge's side. Nothing in the seven channels the being receives changes when the device takes or refuses a press - no touch,
no sound, no sight. What the body has is its own gesture (made on 72% of beats) and its lacks.
Exploratory readings of the same trace, made after seeing it (not registered before; said so), my rebuild of her method:
| starting point of "a use of this input" | events | error, input's mean only -> with the last use's answer (yesterday's unused part / today) |
|---|---|---|
| accepted presses (judge's flag) | 16,950 | .247 -> .080 / .263 -> .048 |
| every beat an input gesture is made | 245,530 | .0305 -> .0305 / .0451 -> .0451 |
| the START of an input gesture (what the body and the record can know) | 32,286 | .0604 -> .0601 / .1036 -> .1028 |
| starts, with "beats since my lacks last rose" and "which input preceded that rise" instead | same | .0630 -> .0613 / .1040 -> .0995 |
Only 18% of gesture starts are accepted, and a third of accepted presses are gesture starts. So Astra's condition is NOT met, and
nothing the body can know stands in for it (3-5% at best). The revision as written has no material in this body: the first broken
link at this device is not memory but SENSING - the body cannot tell "I moved my hand" from "the device took it". The claim of
1129C ("memory") is withdrawn a second time, now for a stated reason. No development copy was built.

## FQ1-R: the act after the first outcome, read from the same trace (tools/fq0_after_outcome.py; exploratory; the baseline of the new main measure)
A check is complete when its outcome is in (a press of the other input: 8 beats later; holding off after a press of the old input:
the late answer's beat). The body's view of the two faults differs only by that outcome, so the use of the outcome is what it does
differently next after the SAME check answered and not answered. 655 of 784 faults have a completed check. Yesterday (hand inputs):
| first completed check | n | next accepted press is the other input | next press is held off after |
|---|---|---|---|
| switch, answered (it had moved) | 194 | .41 | .11 |
| switch, not answered (it was late) | 180 | .26 | .11 |
| wait, answered (it was late) | 113 | .37 | .48 |
| wait, not answered (it had moved) | 98 | .29 | .38 |
Use of the outcome, right direction positive, 95% interval over bodies: after a switch, staying on the other input +.15 [.07, .23];
going back to hold off -.01 [-.07, .06]; after a wait, going to the other input -.09 [-.20, .03]; holding again +.10 [-.05, .24].
Today's cells hold 6-18 faults and cannot be read. So the present being (with Astra's record) uses ONE outcome in one way: an
answered switch makes it stay somewhat more. An empty wait does not send it to the other input, and an empty switch does not send
it back to hold off. The next accepted press comes 7-9 beats after the outcome in every cell - as soon as the device is free.

## Astra's reply 8 (2026-11-29): the touch is put in the world - one paired device, one development reading; memory organ on hold
FQ0 is frozen as the device that does not tell the body its press was taken. Her large gain rested on `accepted`, which the body
cannot see: it stays as the judge's upper bound. The bottleneck named now: the body cannot steadily tell, from its own senses, the
moment from which an answer is worth expecting. Cap: one touch device pair, one development reading. If it fails: no wiring of
the skin by hand, no more lever senses - on to mouth and ear. If it passes: one behaviour judgment in a development copy (after an
unanswered first check, do acts that can split the remaining explanations increase; main = the next gesture TRIED, secondary = the
next press the device took), then mouth and ear all the same. FQ1-R's +.15 is a contrast of two observed conditions, not a causal effect.

## TC1: the paired device with touch, and which sense the body's own record would start from (registered before any run)
Device (tools/device_fault.py --touch 1; FQ0 untouched without the flag): the same two levers and faults. What happens between hand
and lever goes to the one unused place of the skin: nothing while no hand gesture; a GIVE (.5) on the beat the lever travels under
the hand; a hard STOP (1.0) while the hand pushes a lever that is down and locked (the 16 busy beats). The lever travels whenever it
is free and pushed - whether or not anything will follow. Today in this device: the same hands, a wiring not met before (the answer
12 beats after the press instead of 8, the working lever swapped), faults as before.
Scripted check of the skin first (no being): (a) hand on a locked lever -> stop, never give; (b) lever travels on a lever whose
wiring brings nothing (moved fault, the old lever; dead) -> the same give as when a rise follows. Pass: the skin follows contact and
travel exactly, and the share of gives followed by a rise is the same number it would be without touch (it foretells nothing).
The life: s3_e with Astra's scene-1 record, the FQ0 recipe, seed 9952, 48 bodies, 6,000 + 1,200 beats, once. Logged per beat by
COPYING what the body is given (the raw list handed to its organs: the vector channels whole, the ears, the picture as 24 coarse
patches) - the world is not drawn again; a hash of every act and store is compared between a short run with and without the log.
The reading (tools/sense_anchor.py; on the log only; not connected to choice). Target at EVERY beat of every body: does a rise of its
own lacks happen at this beat. Predictors, each learned online per body from the past only, scored on the same beats:
 G  gestures only - beats since each hand gesture last began;
 G+s  the same plus, for ONE nameless sense s, beats since s last changed while a hand gesture was made (per gesture);
 G+s~  the same with the times of s's changes shifted within the body's life (gestures kept).
Every logged sense is treated alike; the learner is given no place numbers, no `accepted`, no fault kinds. The sense is PICKED by the
gain of G+s over G on beats before 3,000, and judged on beats 3,000-6,000 and on today's unseen wiring.
Pass, all of: (1) the picked sense cuts the squared error by at least 10% on the held part and on today, in at least 40 of 48
bodies; (2) its shifted twin gains nothing (under 1%); (3) judge's look afterwards only: the picked sense is one that follows the
hand and lever, not sight swaying with the hand. Also reported, not gated: the gain against the judge's upper bound (`accepted` as
the start), and how long a false expectation is kept - after a fault begins, how many unanswered gives until the predicted chance
of a rise has halved.
Forecast: the skin's give is picked; gain 20-40%; sight is not picked because knowing the gesture already explains its swaying.
I am less sure of today: the lag learned at 8 must be relearned at 12 inside 1,200 beats.

## TC1, before the life is read: the skin check, the hash, and the learner's rate fixed on OTHER data
Skin check (tools/results/tc1_skin_check.json; a hand pushing the first lever on half the beats, 16 bodies a kind, 600 beats): the
give comes exactly when the lever travels, the stop exactly when a locked lever is pushed, nothing without a hand, the rest of the
skin unchanged - in all three kinds alike (gives on 5.6% of beats in each). Gives followed by a rise 8 beats later: 1.00 where the
lever answers, .00 on the moved device's old lever, .00 on the dead one; stops: .00 everywhere. The touch follows hand and lever and
foretells nothing. PASS.
Hash: a short life (16 bodies, 700 beats) with and without the sense log and trace gives the same sha256 over every act and store.
The learner: an online logistic record per body (one weight per gesture and lag up to 40 beats, the same for the sense's changes;
"changed" = more than half that sense's usual beat-to-beat change, upward and downward kept apart - 136 candidates from 68 senses).
Its rate was set on the FQ0-T trace, not on this life: at .1 the judge's upper bound gains only 11-28%, at 1.0 the gesture-only
record becomes worse than a constant; .3 is taken (upper bound 24-37% there). On that trace gestures alone predict no better than a
constant (.0196 against .0193) - so the baseline G is in effect "knows nothing". Known limit, said before reading: a give that
BEGINS a gesture (a third of them) changes the skin upward like any gesture start, so the downward change catches about two thirds.

## TC1 result - FAILS as registered: the sense is found and holds on the lived wiring; on the wiring not met before the gain is gone
The life (s3_e + Astra's record, touch device, seed 9952): deaths 396 / 90, rises 7,103 / 1,600, accepted presses 15,328 / 2,995,
793 faults (FQ0 without touch: 366 / 62) - the touch did not help the life by itself. Own-lack rise agrees with the judge's .994.
The reading (tools/results/tc1_read.json; 136 candidates; picked on beats before 3,000; gain = cut of squared error against gestures only):
| | picked on (<3,000) | held part (3,000-6,000) | today, wiring not met (answer at 12, lever swapped) |
|---|---|---|---|
| PICKED, unnamed: skin place 19 going down (fires on 4.0% of beats) | +14.1%, 48 / 48 bodies | **+21.0%, 48 / 48** | **-6.6%, 7 / 48** |
| the same with its times shifted | +0.7% | +0.05% | +0.3% |
| judge's upper bound (`accepted` as the start) | +23.6% | +29.8%, 48 / 48 | -4.0%, 12 / 48 |
| second: skin place 19 going up (gesture starts, a third of gives among them) | +10.3% | +15.2%, 48 / 48 | -5.0% |
| best of sight and felt motion | -0.03% | -0.15% | |
By the registered conditions: (1) held part MET (21%, 48 of 48), today NOT met; (2) met (shifted twin +0.05%); (3) met - the learner,
given no place and no flag, picked the place where hand and lever meet, and no sight or motion sense gains anything (as forecast:
knowing the gesture explains their swaying). All of (1)-(3) were required: TC1 FAILS, on today alone.
What today's failure is: the judge's upper bound fails there too (-4.0%). The record holds "a rise 8 beats after the give"; today
the rise comes at 12, and inside 1,200 beats the old expectation costs more than the new one gains. It is not the sense that fails
on the new wiring but the fixed lag of the expectation. I forecast doubt here; it is worse than doubt.
A flaw of my reading, harmless this time: the lacks' own rise ("bedrock going up", third and fourth by pick gain, +23% held and
today) is the target itself seen on the same beat - a candidate that should not have been among the 136. It was not picked.
The false expectation (yesterday, picked record): predicted chance of a rise 8 beats after an answered give in normal times .23;
after the 1st unanswered give of a fault .25, 4th .18, 8th .12 - it halves only after about eight unanswered gives (some 140 beats,
most of a fault). The expectation is held long.
By Astra's cap (one device pair, one reading): no wiring of the skin by hand, no further lever senses, no behaviour judgment here.
Next is mouth and ear. What TC1 leaves for it: the picking rule works (gain beyond knowing the gesture; shifted control); the
record's timing must not be a fixed lag learned once; an expectation must be let go faster than eight empty tries.

## Astra's reply 9 (2026-11-29): TC1 closed as failed; mouth and ear open with the existing babble loop; time rules after the baseline
Kept from TC1: on the lived wiring a reader that already knows the gesture picks one unnamed skin change (+21%, shifted twin nil).
On the new wiring neither it nor the judge's exact start helps - and since delay and lever changed together, "the fixed 8-beat
expectation is the only cause" and "let go sooner than eight" stay hypotheses. Candidates that show the target itself are left out
from the start. Mouth and ear: the body of tools/voice_babble.py (no new voice organ now). Two devices: an answering other (hears the
sound actually made, answers shortly after; a mouth moved without sound gets nothing) and a yoked replay (a twin gets the same
answers at the same beats and loudness whatever it does). The body gets its mouth's felt posture and ONE ear with everything mixed;
"my sound began", "the other answered", "an answer was missing" exist only in the judge's ledger. Time: one thing at a time - a
stretch where only the delay changes, a stretch where the other falls silent and later answers again. Cap: one mouth, one other,
one yoked replay, one development baseline.

## ME1: mouth and ear, the first board (registered before the life; CPU only)
tools/mouth_reply.py. 12 pairs of babbling bodies (the VO1 mouth, gestures drawn as in VO1), 5,000 beats. The first of a pair has
an other that answers: when the body's sound BEGINS (its own wave loud after a silent beat) and no answer is pending, the other
answers D beats later with one fixed short sound, mixed into the body's one ear. The second of the pair hears that same answer at the
same beats, whatever it does. Stretches: 2,400 beats D = 3; 1,000 beats D = 6 (only the delay changes); 400 beats D = 3; 600 beats
the other is silent; 600 beats it answers again (D = 3).
Scripted check first: the same mouth gesture occurs with sound and without (already seen in a 500-beat probe: 75 of 81 gestures
both ways; but the felt posture nearly decides it - pressure at or above the third step with lips not shut sounds about 90% of the
time. So "command" and "own sound" can be told apart, "felt posture" and "own sound" hardly; said before the run); a scripted
talker is answered, a scripted mute mover never; the yoked twin's answers do not depend on what it does.
The reading, on the log only (the body's forecaster of VO1 given the last 8 beats instead of one; learned from the past only,
uniformly over what it has lived, block by block of 50 beats; pooled within an arm as in VO1). Target at every beat: what the ear
hears now. Readers: C (its mouth commands), C+E (commands and what the ear heard before), C+F (commands and felt posture), C+F+E,
and C+E~ (the ear's past taken from another time of the same body). The ear's present beat is never an input.
Judged on beats 1,200-2,400 (the first 1,200 are learning): (a) in the answered arm C+E cuts the error at the beats an answer
sounds by at least 20% against C, and C+E~ does not (under 5%); (b) in the yoked arm the reader does not come to expect an answer
after its own sound: the forecast "answer-likeness" 3 beats after its own sound begins, over other beats, stays under a fifth of
what the answered arm's is. Reported, not gated: C+F against C+F+E (does the ear add to posture); after the delay changes, how many
of its own utterances until the forecast at the new beat exceeds the one at the old beat; in the silence, the forecast at the old
beat by count of unanswered utterances; after the other returns, how many until it is back.
The main measure Astra set - the next utterance after an answer came or did not, in clones - CANNOT be read with this body, and I
say so before running: the babbler draws its gestures by lot; nothing it has learned reaches its mouth. Clones would differ by
exactly nothing. That measure needs a body that chooses, which the mouth does not have yet.
Forecast: (a) met; (b) met; the ear adds little to posture for its own sound but is what carries the other's answer.

## ME1 scripted check (tools/results/me1_check.json) - passes in substance, not by the letter I wrote
Talker (voice on four beats, off four): its sound began 29 times, 29 answers, and the yoked twin - doing something else altogether,
sounding on 236 of 240 beats - heard those same 29. Mute mover (pressure nil, tongue and lips thrown about): its sound "began" once,
and it got one answer. I had written "never". Looked at beat by beat: at beat 89 the thrown tongue made a faint click (.0109 against
the loudness line of .0100); every other beat is under .0011. So the other did what the device says - it answers the sound actually
made, not the mouth's movement - and my word "never" was the error, not the device. Nothing was changed. The line stays at .01.

## ME1 result - (a) met, (b) NOT met as registered (my measure was confounded); the old-time expectation stays, as at the lever
The life (tools/results/me1_life.npz; 12 pairs, 5,000 beats, 58 minutes of CPU): sounding on 52% of beats; own sound began 3,257
times in the answered arm (2,671 answers; both arms hear the same 2,671), 3,266 in the yoked; 80 of 81 gestures occur with sound
and without. Answers by stretch: 1,490 / 550 / 239 / 2 / 390 (the two in the silence were already due).
Held beats 1,200-2,400 (tools/results/me1_read.json), squared error of what the ear hears:
| reader | answered arm: all beats | at the beats an answer sounds | yoked arm: at answer beats |
|---|---|---|---|
| C, its mouth commands | .176 | .213 | .556 |
| C+E, commands and the ear's past | .044 | **.073** | .605 |
| C+E~, the ear's past from another time | .186 | .238 | .543 |
| C+F, commands and felt posture | .037 | .168 | .647 |
| C+F+E | .025 | .064 | .626 |
(a) MET: the ear's past cuts the error at answers by 66% against commands alone, in 12 of 12 bodies; the shifted ear makes it 12%
worse. And the ear adds to posture where it matters: 62% at answer beats (posture alone explains its own voice, .037 over all beats,
but not the answer, .168). In the yoked arm nothing predicts the answers (errors .54-.65) - they are not its doing.
(b) NOT MET as registered: forecast answer-likeness 3 beats after its own sound begins, yoked over answered = .48 (bar: under .20).
But the measure is mine and it is confounded - found on reading, said as such: "answer-likeness" is loudness in the other's four
loudest bands, and the body's OWN voice, still sounding 3 beats after it began, is loud there too. In the yoked arm the true value
of that quantity is .275 with no answer at all, and the forecast is .281 - it forecasts its own voice, not an answer. The reading
that is not confounded (made after seeing; not the registered one): forecast answer-likeness at the beats an answer really sounds,
minus elsewhere - answered arm +.60 (heard +.70), yoked arm -.001 (heard +.67). The yoked reader does not come to expect an answer.
I do not turn (b) into a pass: the registered number failed, for a fault of the measure; the device's question is answered by the
second reading and it should be re-registered in that form if it is run again.
The time stretches (answered arm, C+E; forecast above its usual level, by count of the body's own utterances since the change):
| | forecast at +3 (old beat) | forecast at +6 (new beat) | heard at +3 / +6 |
|---|---|---|---|
| delay 6, utterances 1-5 | .56 | .16 | .27 / .62 |
| delay 6, 16-20 | .55 | .25 | .32 / .64 |
| delay 6, 36 and on | .47 | .15 | .25 / .55 |
| silent, 1-5 | .46 | | .31 |
| silent, 16-20 | .42 | | .24 |
| silent, 26-30 | .50 | | .37 |
| answers again, 1-5 | .49 | | .68 |
In about fifty utterances a body after the delay changed, the forecast never moves to the new beat (.15 at the end against .55
heard) and stays at the old one (.47 against .25 heard, which is its own voice). In about thirty-three unanswered utterances the
forecast at the old beat does not fall (.46 -> .50). When the other answers again nothing had been lost. Same as at the lever
(TC1: the gain gone on the new wiring; eight empty gives to halve): what was learned about WHEN stays as learned.
Astra's condition for opening a common revision of the time memory - "it points at its own sound rightly, yet the expectation
stays at the old time" - is met in two tasks. Caution, mine: the two readers are different learners (the lever's logistic record at
a fixed rate, the mouth's forecaster replaying all it has lived uniformly, as VO1 did); the symptom is common, a common cause is
not yet shown.
The main measure (the next utterance after an answer came or did not, in clones) was not read, as said before the run: this body
draws its gestures by lot.

## ME1 result - (a) met, (b) NOT met as registered (my measure was confounded); the old-time expectation stays, as at the lever
The life (tools/results/me1_life.npz; 12 pairs, 5,000 beats, 58 minutes of CPU): sounding on 52% of beats; own sound began 3,257
times in the answered arm (2,671 answers; both arms hear the same 2,671), 3,266 in the yoked; 80 of 81 gestures occur with sound
and without. Answers by stretch: 1,490 / 550 / 239 / 2 / 390 (the two in the silence were already due).
Held beats 1,200-2,400 (tools/results/me1_read.json), squared error of what the ear hears:
| reader | answered arm: all beats | at the beats an answer sounds | yoked arm: at answer beats |
|---|---|---|---|
| C, its mouth commands | .176 | .213 | .556 |
| C+E, commands and the ear's past | .044 | **.073** | .605 |
| C+E~, the ear's past from another time | .186 | .238 | .543 |
| C+F, commands and felt posture | .037 | .168 | .647 |
| C+F+E | .025 | .064 | .626 |
(a) MET: the ear's past cuts the error at answers by 66% against commands alone, in 12 of 12 bodies; the shifted ear makes it 12%
worse. And the ear adds to posture where it matters: 62% at answer beats (posture alone explains its own voice, .037 over all beats,
but not the answer, .168). In the yoked arm nothing predicts the answers (errors .54-.65) - they are not its doing.
(b) NOT MET as registered: forecast answer-likeness 3 beats after its own sound begins, yoked over answered = .48 (bar: under .20).
But the measure is mine and it is confounded - found on reading, said as such: "answer-likeness" is loudness in the other's four
loudest bands, and the body's OWN voice, still sounding 3 beats after it began, is loud there too. In the yoked arm the true value
of that quantity is .275 with no answer at all, and the forecast is .281 - it forecasts its own voice, not an answer. The reading
that is not confounded (made after seeing; not the registered one): forecast answer-likeness at the beats an answer really sounds,
minus elsewhere - answered arm +.60 (heard +.70), yoked arm -.001 (heard +.67). The yoked reader does not come to expect an answer.
I do not turn (b) into a pass: the registered number failed, for a fault of the measure; the device's question is answered by the
second reading and it should be re-registered in that form if it is run again.
The time stretches (answered arm, C+E; forecast above its usual level, by count of the body's own utterances since the change):
| | forecast at +3 (old beat) | forecast at +6 (new beat) | heard at +3 / +6 |
|---|---|---|---|
| delay 6, utterances 1-5 | .56 | .16 | .27 / .62 |
| delay 6, 16-20 | .55 | .25 | .32 / .64 |
| delay 6, 36 and on | .47 | .15 | .25 / .55 |
| silent, 1-5 | .46 | | .31 |
| silent, 16-20 | .42 | | .24 |
| silent, 26-30 | .50 | | .37 |
| answers again, 1-5 | .49 | | .68 |
In about fifty utterances a body after the delay changed, the forecast never moves to the new beat (.15 at the end against .55
heard) and stays at the old one (.47 against .25 heard, which is its own voice). In about thirty-three unanswered utterances the
forecast at the old beat does not fall (.46 to .50). When the other answers again nothing had been lost. Same as at the lever
(TC1: the gain gone on the new wiring; eight empty gives to halve): what was learned about WHEN stays as learned.
Astra's condition for opening a common revision of the time memory - "it points at its own sound rightly, yet the expectation
stays at the old time" - is met in two tasks. Caution, mine: the two readers are different learners (the lever's logistic record at
a fixed rate, the mouth's forecaster replaying all it has lived uniformly, as VO1 did); the symptom is common, a common cause is
not yet shown.
The main measure (the next utterance after an answer came or did not, in clones) was not read, as said before the run: this body
draws its gestures by lot.
The revision's shape and forecast, written before any change and NOT opened: trust in an expectation follows how it has fared
lately - when its forecasts have been missing, what was lived lately weighs more; when they hold, learning is slow. One rule for
the lever's record and the mouth's forecaster. If right: (i) mouth - within 15 of its own utterances after the delay changes the
forecast at the new beat exceeds the old; in the silence the expectation halves within 5 and is back within 5 when the other
returns; (ii) lever - TC1's today shows a gain above zero (the upper bound too); (iii) cost - error on unchanged stretches no more
than 5% worse. If only one of (i), (ii) holds, the cause was not common.

## Astra's reply 10 (2026-11-29): the time revision is opened now, once, on the same two logs; the choosing mouth after it
Where ME1 stands, in her words: the material to forecast an answer is there; "it sounded again to check the answer" is the next gate.
The windows are long enough already (mouth 8 beats for +6, lever 40 for +12) - no longer memory. Hypothesis, without presuming one
cause: when recent outcomes keep missing the old expectation, adapting faster to what was lived lately learns the new time and
keeps the stable stretches. Rules of the reading: each beat's forecast is frozen before the outcome is seen; a miss is measured
against that output's own error when it was steady; the stretch boundaries and the judge's ledger are used for scoring only. Two
controls with the same number of updates: the rule as it was, and "always fast". If always fast does as well, the simpler rule is
taken. In the mouth the body's own lingering voice is taken out of the score, from the judge's ledger. Development reading (both
logs have been looked at); if only one task passes, the rule is not raised into the one being as a common principle.
The choosing mouth: the babbling body with the second bedrock (progress of its own learning) reaching its mouth; no "sound again if
unanswered", no reward for an answer; opened even if the time rule fails. One time-rule reading, then one behaviour test.

## TR1: the time rule, read once on me1_life.npz and tc1_own_trace.npz (registered before it runs; no new life)
The rule, one for both readers: the reader keeps, per output, a fast and a slow running mean of its own squared miss (taken from
forecasts frozen before the outcome). Their ratio (fast over slow, between 1 and 4) says how badly it has been missing lately
against its own steady level. Lever record: its step size is the old one (.3) times that ratio. Mouth forecaster: the share of
each learning batch drawn from the last 200 beats instead of from all it has lived is (ratio - 1) / 3. Controls: OLD (ratio held
at 1) and ALWAYS FAST (ratio held at 4), same updates. The mouth reader learns every 10 beats with 20 steps (the same total as ME1's
50 / 100) in all three, so that single utterances can be told apart.
Judge's ledger for the mouth (tools/mouth_reply.py own): the answered arm's gestures are played through the mouths again without
the other, giving what the ear would have heard of its OWN voice alone on every beat; checked to equal the life's ear on beats with
no answer. "Expectation of an answer" at a beat = the forecast's loudness in the other's four loudest bands minus the own-voice-only
value there. If the replay does not reproduce the life, the silence criterion is declared unreadable rather than scored.
Bars, fixed as proposed (answered arm, reader C+E; lever: the picked skin cue of TC1, fixed):
 mouth-1: after the delay changes, by the body's 11th-15th utterance the expectation at +6 exceeds the one at +3;
 mouth-2: in the silence, by the 6th-10th unanswered utterance the expectation at +3 is at most half its level in the last stable stretch;
 mouth-3: after the other returns, by the 6th-10th utterance it is back to at least three quarters of that level;
 lever: on today's unseen wiring the gain of the skin cue over gestures only is above zero (the judge's upper bound reported beside it);
 cost: on the stable stretches (mouth 1,200-2,400; lever 3,000-6,000) the error is no more than 5% worse than OLD.
Per-body numbers are kept. Forecast: the adaptive rule meets mouth-1 and the lever; mouth-2 is the one I doubt (ten utterances are
few for a net); always fast will meet the changes and fail the cost.

## TR1 result - the rule I proposed FAILS in both tasks; "always fast" passes the lever and half of the mouth; nothing is raised into the being
Judge's ledger: the replay of the answered arm's own voice reproduces the life exactly (largest difference on beats without an
answer 0.0), so the mouth's score is taken with the body's own lingering voice removed.
Lever (tools/results/tr1_lever.json; TC1's picked skin cue, fixed; 48 bodies):
| rule | mean ratio (held / today) | held: gain of the cue, bodies | today: gain of the cue, bodies | today: judge's upper bound | cost on held against OLD |
|---|---|---|---|---|---|
| old | 1.0 / 1.0 | +21.0%, 48 | -6.6%, 7 | -4.0% | 1.000 |
| adaptive (registered) | 1.24 / 1.37 | +21.8%, 48 | **-2.3%, 16** | +3.8% | .994 |
| always fast | 4.0 / 4.0 | +28.5%, 48 | **+7.3%, 32** | +20.9% | **.972** (better) |
Mouth (tools/results/tr1_mouth.json; answered arm, reader C+E, 12 bodies; expectation of an answer = forecast minus own voice alone):
| rule | mean ratio | new beat over old by utterances 11-15 (+6 / +3; bodies) | silence, 6-10: expectation against half the stable level | return, 6-10: against three quarters | cost on held |
|---|---|---|---|---|---|
| old | 1.0 | no (.03 / .33; 0 of 12) | .30 against .08 - no | (never fell) | 1.000 |
| adaptive (registered) | 1.11 | no (.03 / .30; 0 of 12) | .24 against .09 - no | (never fell) | .993 |
| always fast | 4.0 | **yes (.23 / .05; 11 of 12)** | .15 against .05 - no (reaches nil by 16-20) | .06 against .07 - no (back by 11-15) | **1.095 - over the 5% bar** |
By the registered bars: the adaptive rule meets the cost bar and nothing else, in either task. Its ratio hardly leaves 1 (1.1-1.4):
a miss at the few beats where an answer was due is thinned out in the running mean over all beats, so the reader never notices that
it has been missing. My forecast (adaptive meets mouth-1 and the lever) was wrong.
Always fast: the lever passes whole - today's gain positive in 32 of 48 bodies and the stable stretch better, not worse. The mouth
moves to the new beat within 11-15 utterances in 11 of 12 bodies, but lets go and comes back one step of five utterances later than
the bars ask, and costs 9.5% on the stable stretch. My forecast for it (meets the changes, fails the cost) held for the mouth and was
wrong for the lever, where it costs nothing.
Verdict under Astra's rule: no rule passes both tasks, so none is raised into the one being as a common principle. What stands:
the old expectation at the old time is a matter of how fast lately lived things are learned, not of the window or the cue - in both
tasks learning faster moves the forecast to the new time. What is not solved: doing so without paying on the stable stretch at the
mouth, and noticing a miss at rare beats at all. The cap (one reading) is used; no second rule is tried.

## ME2: the choosing mouth - does the same heard answer change what it tries next, by what its own sounding had to do with answers before? (registered before any run; one behaviour test)
tools/mouth_choose.py. CPU only. The babbling body of VO1 / ME1 with the second bedrock reaching its mouth: its forecaster (the
"old" one of TR1: commands and the ear's last 8 beats, replaying uniformly what it has lived) is compared at every beat with itself
of up to 500 beats ago; the progress of its own learning on that beat (old miss minus present miss, never below nil) is the only
thing it values. A second small net learns, from lived beats only, how much such progress followed each mouth gesture in each heard
situation over the next 8 beats; at each new gesture the body takes the gesture it values most (one time in five a drawn one, as
before; how long a gesture is held is drawn as before). Candidates are the 81 mouth gestures it always had; staying silent is among
what they can do. Nothing says "sound again if unanswered"; nothing rewards an answer.
Three kinds of body, 12 each, reared 3,000 beats: ANSWERED (the other answers the sound it actually begins, 3 beats later), YOKED
(hears the answers of its pair in the answered group, whatever it does), ANSWERED WITH THE BEDROCK OFF (same world; gestures drawn
by lot). One forecaster and one valuer per kind (as VO1 pooled its forecaster).
The test (learning stopped; 10 trials a body): beside each body runs a twin mouth given the same gestures beat for beat (the mouth
is deterministic - TR1's replay differed by 0.0; the twin's ear is checked against the body's before every split). When the body
has just begun a sound of its own, it is split in two with the same state and the same stream of lots: one twin hears the familiar
answer 3 beats later, the other hears everything the same except that answer. No other answers sound for 20 beats. The same is done
to all three kinds.
Main measure: over the 17 beats after the answer's beat, the share of beats on which the two twins TRY different mouth gestures.
Secondary: the difference in beats until the next sound of their own begins; the difference in sounding beats (what the mouth
actually did). The bedrock-off kind must show exactly nil (it cannot use what it hears) - the check of the test itself.
Bar: the answered kind differs more than the yoked kind - difference of the main measure above nil with its 95% interval over
bodies. Sounding more is not a pass in any kind. Whatever the direction of the change, it is reported, not judged.
Forecast, plainly unsure: progress of learning is small once the answer is learned, so the valuer may hold little; I expect both
kinds to split a little and the answered kind not clearly more. A fail here would say the forecaster's knowledge of the answer
does not reach choice through this bedrock - the same wall as "value does not move choice", met again at the mouth.

## ME2, amended before the run (found in a 2-body smoke run on another seed; no test data seen)
(1) A twin mouth started beside a living body does NOT come to sound the same (ears differ by .02-.07 after 25 beats of the same
gestures - the mouth program keeps state beyond its posture). So the split is made otherwise: at the body's own sound two FRESH
mouths are brought to that moment by the same last 40 gestures from the same posture and given the body's state. The two are
identical to each other beat for beat (difference 0.0 in the smoke run); they are close to, not the same as, the mouth they were
split from. The comparison is twin against twin, so this is what the test needs. The body itself lives on untouched.
(2) Between trials the yoked kind hears its pair's answers as they fell in the last 1,000 beats of rearing (a tape), so that its
world at the test is the one it was reared in.
(3) A first slip of mine in the tool (the ear's value taken for the sound wave) stopped the first smoke run; fixed before anything ran.

## ME2 re-registered before any test data (Astra's reply 11; the founder: "an hour and a half is too long - simpler and surer")
The first full run was stopped unread (about twenty minutes in, still rearing) when Astra's reply fixed the measure differently from
mine. Taken over as given: TR1's verdict stands, no common rule is raised, no more tuning of the time rule.
(1) The bedrock: only progress really gained so far (old miss minus present miss on the beat lived, never below nil) - as built;
a sound that is merely badly forecast earns nothing; an answer is never a reward.
(2) ONE main measure, replacing mine ("share of beats the tried gestures differ", now only reported): after a sound of its own the
body is split; one twin hears the expected answer. Over the 17 beats after the answer's beat: beats until it next TRIES to sound
(pushes its breath up while its own sound is not there); a twin silent to the end counts as 18. Doing more earns nothing.
(3) The core comparison: the effect of the answer (the absolute difference between the twins, per body) in bodies reared with an
other that answered their sound against bodies reared with the same sounds replayed; the bedrock-off kind must be exactly nil.
Bar: answered minus yoked above nil with its 95% interval over bodies. The signed effect is reported, not judged. Each body's
chances are written down: its share of sounding beats, own sounds begun, answers heard, answers that fell 3 beats after its own sound.
Speed, the founder's point: the mouths were rendered one at a time. Read at once (a thread a mouth) they render 415 beats a second
instead of 36; nothing else is changed, the same 12 bodies a kind, 3,000 beats and 10 trials - about a quarter of an hour.

## ME2 result - NOT met: the answer changes what the choosing mouth tries next, but no more in the bodies whose own sound had brought the answers
tools/results/me2_choose.json (12 bodies a kind, 3,000 beats reared, 10 trials a body - all 360 splits fell at a sound of the body's
own; the twins' ears identical at every split, 0.0; 636 seconds).
What each kind had the chance to hear in rearing (mean a body): answered - sounding on 33% of beats, own sound begun 186 times,
178 answers heard, 177 of them 3 beats after its own sound; yoked - 28%, 111 times, the same 178 answers, 7 of them 3 beats after
its own sound; bedrock off - 54%, 159 times, 153 answers, 151 after its own sound. Fewest own sounds in any body: 96.
The main measure - beats until it next tries to sound, the twin that heard the answer against the twin that did not:
| kind | absolute difference between the twins (mean over bodies) | with the answer / without | silent to the end (of 120): with / without |
|---|---|---|---|
| reared with an other that answered its sound | **1.57** | 8.2 / 8.5 | 18 / 20 |
| reared with the same answers replayed | **1.65** | 9.8 / 10.5 | 29 / 33 |
| bedrock off (gestures by lot) | 0.00 exactly | 11.3 / 11.3 | 43 / 43 |
Answered minus yoked: -0.08, 95% interval over bodies [-0.96, +0.78]. The bar (above nil) is NOT met. The test itself holds: the
bedrock-off kind is exactly nil in all 12 bodies.
Reported, not judged: the tried gesture differs between the twins on 24% of beats in the answered kind and 23% in the yoked;
signed, the twin without the answer tries a little later in both (+0.3 and +0.7 beats). Sounding beats 6.5 / 6.5 and 7.3 / 7.0.
Reading. Astra's sentence for this case: if both histories react alike, it is a reaction to sound and no more. That is what was
found. The answer is heard and it moves the mouth - but a body that sounded 177 times and was answered 177 times moves it no more
than a body for which the same sounds came whatever it did. The forecaster of the answered kind holds the relation (ME1: error at
answers -66% with the ear's past); it does not reach the choice through the progress of learning. My forecast (both split a
little, the answered kind not clearly more) held. This is the wall named before - "value does not move choice" - met again at
the mouth, now with a clean control.
Two things seen in rearing, not asked: with the bedrock on, bodies sound less (33% and 28% of beats against 54% by lot) - what
they value is not sounding as such; and the progress of learning stays small and falls (about .05 at 1,500 beats to .02 at 3,000
in the answered kind), with one late jump in the yoked kind (.17 in the last 500 beats) that I have not explained.
Limits said plainly: one forecaster and one valuer are shared by the 12 bodies of a kind (as VO1 did), so "bodies" are not
independent minds and the interval over bodies is narrower than it should be - which makes the failure, not the test, safer.
The valuer sees commands and the ear's last 8 beats, the same window as the forecaster. The cap (one behaviour test) is used.

## Astra's reply 12 (2026-11-29): ME2 closed as registered; where the bottleneck sits is left open; next the being that USES an answer
Her reading: the path from ear to act works (the answer changed the next try; with the bedrock off the same intervention did exactly
nothing). Not met is only that the history of having brought the answer makes the reaction larger. Two things forbid "value does
not reach choice" as a verdict: a body that has learned well may react LESS when the expected answer comes (progress of learning
falls silent once a thing is known); and ME1's reader is not ME2's learner; twelve bodies shared one net, so the interval is not one
over independent minds. To be told apart: "cannot use the forecast in action" from "has no reason to use, now, what it has learned".
First a reading without a new life, from ME2's actual learning state: (1) does the forecaster tell the candidates apart at the
answer's beat, (2) did the bedrock have a difference to prefer, (3) where preferences differed, did choice follow. If the state is
not kept: unreadable, and ME2 is not run again.
THE READING IS UNREADABLE. tools/mouth_choose.py kept the trials and the rearing counts (tools/results/me2_choose.json) and nothing
of the minds: not the forecaster, not the valuer, not what they had lived. My omission - a test whose failure needs explaining must
keep its learner. From now on a behaviour test saves its nets and lived record. ME2 is not rerun.
Next, hers: the first bedrock is used, but an answer must never fill the body ("answer received -> lack falls" would be "get
answers" under another name). The hand device has two inputs; which one restores the body changes now and then; the other makes a
different sound according to that state when the body sounds. The answer fills nothing; the hand on the real device does. Nothing
tells which sound goes with which hand or when to sound. Main measure: sounding by itself when the state is uncertain, and using the
answer to better its first hand choice - not how often it sounds. First a small scripted check: using the answer betters the choice;
knowing the state already, or shuffled answers, take the gain away. A development probe until repeated with independent minds.

## AU0: the world where an answer is worth using - scripted check only (registered before it runs; no being; CPU)
tools/ask_world.py. One scalar body store (as the lever world: -.004 a beat, death at nil, refilled). Two hand inputs; the device
is busy 16 beats after a press it takes. The working input brings +.30 eight beats later; the other brings -.10 fourteen beats
later (the lever world's own rule, so a wrong press costs). Which input works changes, unseen, every 40-80 beats. An other hears
the sound the mouth actually begins and 3 beats later answers with one of two fixed sounds, by which input works NOW. Answers fill
nothing. Shuffled world: the same two sounds as often, drawn without regard to the device.
Hands by script (the script's ear is the body's ear: it hears the mixed ear and must tell the two answers apart by it):
 stay-or-shift: never sounds; keeps the input that brought a rise, shifts after a press that brought none;
 asks-first: before every press it sounds, hears, and presses the input the answer names;
 asks-when-unsure: sounds only when its last press brought no rise or its last rise is more than 40 beats old; else as stay-or-shift;
 asks-first in the shuffled world; and a judge's hand that is told the working input (the bound).
Read over 4,000 beats a hand: share of presses on the working input; the same for the first press after each change; rises, falls,
deaths; sounds made; and how often the script's ear names the answer rightly.
Pass of the WORLD (not of any being): asks-first clearly above stay-or-shift on the first press after a change and on deaths or
rises; in the shuffled world asking is no better than a coin; the ear tells the two answers apart at least 9 times in 10 through
its own voice. If asking does not pay here, the world gives a being no reason to ask and must be changed before anything lives in it.
I expect a difficulty: with two inputs a failed press already tells which input works, so asking pays only by sparing that one press
- the check will say how much that is.

## AU0 result - the world passes its check: an answer used betters the hand; one thing Astra's table needs is NOT in it yet
tools/results/au0_script.json (4,000 beats a hand; 66 changes of the working input; the two answers differ by .087 a band in the ear).
| hand by script | presses on the working input | first press after a change right | rises / falls / deaths | sounds | its ear names the answer |
|---|---|---|---|---|---|
| told the working input (bound) | .99 | .97 | 220 / 2 / 0 | 0 | |
| stay-or-shift, never sounds | .70 | **.00** | 156 / 66 / 0 | 0 | |
| asks first, every press | .99 | **.97** | 179 / 2 / 0 | 182 | 1.00 |
| asks only when unsure | .69 | .02 | 142 / 65 / 0 | 66 | 1.00 |
| asks first, answers shuffled | .55 | .59 | 96 / 82 / 4 | 182 | 1.00 |
The world's bars: asking first is far above stay-or-shift on the first press after a change (.97 against .00; falls 2 against
66); with shuffled answers asking is a coin and worse than not asking (4 deaths); the script's ear tells the two answers apart
every time through its own voice. PASS - a being has a reason to ask here, and the reason is its own body, not the answer.
What the check also shows, as I expected and worse: "asks only when unsure" gains NOTHING (.02). In this world nothing the body can
sense says the state has changed except a press that brought no rise - and with two inputs that press has already told it which
input works. So the hand that waits to be unsure asks too late, every time. Asking pays only BEFORE the press, on no sign at all,
and it costs nothing here (asking during the busy beats is free) - so the best hand simply asks before every press. Astra's first
row ("the state already confirmed / not yet confirmed -> does sounding differ when the information is needed") has no two sides
in this world as built: after every rise the state is equally (un)sure, about a quarter likely to have changed by the next press.
For that row the world needs one of: a cost of sounding (breath taken from the body) together with stretches that differ in how
stale the body's knowledge is, by its OWN doing (it rested long / it has just pressed) - or it must be dropped from the measure.
Not decided by me; no being has been put in. Also noted: the asking hand as scripted presses less often (182 against 223) because
it asks after the device is free; a hand asking during the busy beats would lose nothing.

## Astra's reply 13 (2026-11-29): (a) - a cost of sounding and moments where the body's own evidence differs in worth; the small body approved; no new chooser this time
Taken over: finding before any being lived that "ask when unsure" cannot be judged in AU0 is the progress. A cost of sounding is
allowed as breath actually spent - the same for a sound to itself, with no other there, or wrongly answered; the world never reads
"a question" and never fills the body for an answer. Cost alone is not enough: there must be moments, before the hand moves, where
the evidence the body already has is worth differently - RECENT (a hand result a moment ago) and STALE (long since, the wiring may
well have changed) - kept in the judge's ledger, never given to the body as a flag; lack, hand availability and answer delay
matched. One rule for the cost: from the same start, hand at once against sound-then-hand, by script, compared on the body's
wholeness over the same time. Recent: the hand at once must be better; stale: asking first must be better; shuffled answers: that
gain must vanish. If no reasonable cost gives this reversal the world is closed there. The cost is never tuned to what a being does.
Body: the babbler plus the hand (rest / first / second) and one inside; forecaster of ear and inside, both bedrocks, the ME2 kind
of valuer; every body its own nets and record; learner, preferences per candidate, choices and outcomes saved at each split.
Pass = two things together: (1) per body, sounding-first when stale minus when recent, larger where answers go with the device than
where they are shuffled; (2) split right after a sound of its own - the real answer against an answer of the same length that
says nothing - the first hand choice more right with the real one. Always-ask and never-ask stand beside. Cap: one scripted check,
one development baseline.

## AU1: is there a cost at which asking pays only when the body's knowledge is stale? (scripted; registered before it runs; no being)
tools/ask_world.py (au1). The AU0 world with: the working input changing every 150-250 beats (so that a fresh hand result is worth
much and an old one little); breath as cost - each beat the store loses c times the breath pushed (a call by script: one beat at
eight tenths); drain .003 a beat. Where stale moments come from in a life, without any flag: the device is not always there - it
withdraws for 50-100 beats after 120-200 present, and the hand feels it (TC1's touch: a give when the lever travels, a stop on a
locked lever, nothing when no lever is under the hand). After an absence the last hand result is old.
The check itself needs no mouth (AU0 showed the ear names the answer every time): 20,000 matched starts a cell, the same store
(.4 / .6 / .8), the hand free, the device there, the body holding the input that last brought a rise - which it did 17 beats ago
(RECENT) or 100 beats ago (STALE; the wiring having gone on changing meanwhile by the world's own clock). From there: hand at once,
or one call, the answer 3 beats later, then the hand named; both go on as stay-or-shift. Scored on the mean store over the next
100 beats. Cost swept: 0, .02, .05, .10, .15, .20, .30.
Pass of the world: a range of cost exists where asking is worse than the hand at once when RECENT and better when STALE, at every
store level, and with shuffled answers asking is not better in either. The cost for the baseline is then the middle of that range,
fixed here and not touched again. If there is no such range: the world is closed.
My arithmetic beforehand: a wrong press costs about .40 (a fall and a rise lost); the wiring has changed by the next press with
chance about .09 when recent and about .4 when stale; a call delays the press by 4 beats. So I expect the reversal for costs from
near nil up to about .2, and the middle near .10.

## AU1 result - the world stands: a cost exists at which asking pays only when the body's knowledge is stale (tools/results/au1_cost.json)
20,000 matched starts a cell; gain of asking first over the hand at once, in mean store over the next 100 beats (standard error under .0006):
| cost c | RECENT (hand result 17 beats old; the held input right .91): store .4 / .6 / .8 | STALE (100 beats old; right .48): .4 / .6 / .8 | stale, answers shuffled |
|---|---|---|---|
| 0 | -.015 / -.009 / -.003 | +.058 / +.040 / +.024 | -.039 / -.027 / -.014 |
| .02 | -.022 / -.014 / -.005 | +.050 / +.035 / +.022 | -.049 / -.035 / -.019 |
| .05 | -.035 / -.022 / -.008 | +.036 / +.026 / +.019 | -.067 / -.048 / -.027 |
| .10 | -.056 / -.035 / -.016 | +.016 / +.014 / +.010 | -.094 / -.068 / -.041 |
| .15 | -.077 / -.049 / -.029 | -.004 / -.001 / -.002 | |
| .20 and .30 | negative | negative | |
The reversal holds at every store level for costs 0 to .10, and with shuffled answers asking never pays. PASS. The middle of the
range is taken and fixed: **c = .05** (the store loses .05 times the breath pushed, each beat). Said plainly: at cost nil the
reversal is there only because the scripted asker presses 4 beats later; a cost makes it hold for an asker that loses no time.
I ran a reduced-size trial of the same computation first to time it (same seed, 4,000 starts) and saw the same range before the
registered run - a world's arithmetic, not a being's data, but said.

## AU2: the baseline of independent small bodies - does one that knows lately use its hand at once, and one whose knowing is stale sound first and use what it hears? (registered before the life; one development baseline)
tools/ask_body.py. CPU only. The body: the babbler's mouth and ear, the hand (rest / first / second), one inside; the touch of
TC1 at the hand (a give, a stop, nothing - nothing also when the device is away). Its mind, EVERY BODY ITS OWN: a forecaster of
what it will sense next (ear, inside, touch) from its last 8 beats of commands and senses; a valuer of the ME2 kind over the 243
gestures (81 of the mouth x 3 of the hand), learning what followed each in the next 16 beats; valued are the two bedrocks only - the
change of its own wholeness (1 - lack squared) and the progress of its own learning (scaled, as in the being, to the size of one
beat's change of wholeness). One time in five a gesture by lot; holds drawn as before. Death at an empty inside, refilled, the
life goes on. No "sound when unsure", no reward for an answer, no flag of knowing; the chooser is ME2's, nothing new.
The world is AU1's with the real mouth: c = .05 on breath pushed, whatever the sound is for; drain .003; the working input changes
every 150-250 beats; the device is away 50-100 beats after 120-200 there; the other answers the sound actually begun, 3 beats
later, by the input that works then - or, in the SHUFFLED arm, by lot. 12 bodies an arm, 6,000 beats, one run.
Kept: every body's nets and lived record at the end of the life; at every split the valuer's preference for all 243 gestures,
the choice, and what ear and inside did after. Read beside, never fed back.
Measure 1 (when it sounds), last third of the life, judge's ledger only: a "turn" runs from a beat the device is there and free
to the next press it takes. RECENT turn: its last own rise at most 25 beats before. STALE turn: its last own rise 80 beats or more
before. A turn counts as sounded-first if a sound of its own began in it before the press. Turns ending in death or the device
leaving are dropped and counted. Compared within the same fifth of the inside's level (so that hunger is matched), per body:
rate when stale minus rate when recent. A body with fewer than 10 turns of either kind is left out and counted. Bar: the mean of
that difference in the coupled arm exceeds the shuffled arm's by at least .10, the 95% interval over bodies above nil.
Measure 2 (what it does with the answer), learning stopped, up to 10 splits a body: when it has just begun a sound by itself with
the device there, it is split (fresh mouths brought to the moment, the world copied); one twin hears the real answer, the other
one of the two sounds by lot. Over the next 30 beats: was its first taken press on the working input. A twin that takes no press
is reported and counts as not right. Bar: in the coupled arm the real answer's twin is right more often, the 95% interval over
bodies above nil. Bodies that never sound give no splits; that is counted and is itself a result.
PASS only if both bars are met. Beside, by script in the same world and time: always asks, never asks (stay-or-shift).
Forecast: the cost makes the babbler's idle breath deadly at first (breath pushed on most beats), so the first thing wholeness
must teach the mouth is quiet. I expect that to happen, and I expect it to go too far: bodies that seldom sound, too few stale
turns sounded-first to tell arms apart, and few splits. Measure 1 most likely not met; measure 2 unreadable or nil. If the mouth
does not even fall quiet, the first bedrock does not reach this chooser at all and that is the finding.

## AU2 result - NOT met, and the question was not reached: this small body's hand does not follow its own results
tools/results/au2_baseline.json (12 independent bodies an arm, 6,000 beats, 19 minutes; learners kept in probe-work/au2_state:
nets, lived records, per-beat ledgers; 120 splits an arm with the valuer's 243 preferences each).
| | coupled arm | shuffled arm | beside, by script |
|---|---|---|---|
| measure 1: sounded-first when stale minus when recent (mean over bodies read) | -.013 (11 bodies) | -.008 (11 bodies) | |
| measure 2: first press right, real answer / answer by lot | .50 / .49 | .49 / .49 | |
| last third: presses on the working input | **.49** | .50 | never-asks hand .9+ |
| last third: mean wholeness; deaths | .71; 151 | .72; 152 | .98; 0 (both scripts) |
| breath pushed, first 500 beats -> last third | .24 -> .10 | .23 -> .10 | |
Measure 1: coupled minus shuffled -.005, interval [-.044, +.037]; bar (+.10) NOT met. Sounding first hardly occurs at all:
of about 45 recent and 20 stale turns a body, 0 to 4 are sounded-first, in both arms alike.
Measure 2: the real answer's twin and the by-lot twin make the same first press in all but one of 240 splits (.008, [0, .025]);
bar NOT met. Every body gave its 10 splits, so they do sound of themselves - the answer simply changes nothing in the hand.
What the kept ledger shows (read beside, after): the hand does not use its own result. After a press that was right the next
press is on the same input .54 of the time; after a press that was wrong, .52. Presses land on the working input half the time -
below the scripted hand that never asks. So the body fails before the question of asking begins: it has not found "the input that
just restored me" at all, which the integrated being found at the lever with its per-body record (scene 1).
The cause I can name is in my own build, and it was in the registration: the body sees its last 8 beats, a press cycle is 17
beats and the rise comes 8 beats after the press - at the moment of the next press neither its last press nor (but for one beat)
its last rise is inside what it sees. It cannot know which input it pressed last, so nothing it could learn tells the inputs apart.
The same window came with ME2's chooser, where it sufficed (the answer falls 3 beats after the sound). I took it over without
checking it against this world's clock - the scripted check tested the world, not whether this body's window can hold the world.
What did work: the first bedrock reaches the mouth - breath pushed fell from .24 to .10 and stayed, in every body's own mind
(my forecast "it will fall quiet" held; "too quiet to give splits" did not - they still begin a sound about 30 times a third).
Verdict: AU2 fails as registered. It says nothing yet about asking, because the hand's own evidence never entered the mind that
chooses. The cap (one baseline) is used; nothing was rerun. The learners are kept this time, so Astra's three readings are possible
on this run: does the forecaster tell candidates apart, did the bedrock have a preference, did choice follow.
A rule for myself from this: before a being lives in a world, check by script not only that the world rewards the act, but that
what the body is given can hold what the act depends on (here: one press cycle).

## Astra's reply 14 (2026-11-29): AU1 = the world passes, AU2 = the being does not; next one run is (a), 8 against 24 beats - after one reading of the kept record
"The window is too short" is likely, not settled: the lack's present level, a repeated gesture or a lingering touch could carry the
last hand result indirectly. So first, from the kept AU2 record: at the moment the next hand is chosen, can "which hand last, and
did the body recover after it" be read from what the body was actually given? The same simple reader for 8 and for 24 beats, no
crossing of lives, the judge's ledger only as the answer key, and the share of ALL choices that could be read. And from the kept
learners: the same mouth gesture held, only the hand changed - the valuer's preference between the two. What cannot be restored
stays unmeasured. Rule: read at 24 but not at 8 -> the window is widened (one run); read at 8 too, yet unused -> the bottleneck is
learning or choosing, not lost information; not read at 24 either -> no new life is spent on widening.
The 24-beat run, if opened: cost .05, world, chooser, learning budget fixed; the 21-beat record of (b) not added; any growth of
parameters or computation stated; beside it, the oldest 16 beats masked in the same net. First judgment where the wiring has held
and both hands are possible: does it repeat the hand that restored it and leave the hand that cost it (AU2: .54 against .52), and
does the share of presses on the working input rise from .49. Then, fixed beforehand: hand still blind -> stop, no more widening;
hand alive but real and by-lot answers give the same press -> the time threshold is passed, next link is ear-to-hand; real answer
betters the hand but no more asking when stale -> uses a given cue, does not choose when to check; all three -> first candidate,
then a sealed transfer. Also hers: breath falling .24 -> .10 fits the cost but does not by itself show the first bedrock as its
sole cause - I had called it a first positive sign; taken back to "consistent with".

## AU2-R: reading the kept record - can what the body was given hold its last hand result? (registered before the reading; no new life)
tools/ask_read.py, on probe-work/au2_state (both arms, 24 bodies). Every beat's command (mouth step, hand) and senses (ear, inside,
touch) are rebuilt from each body's lived record; the judge's ledger gives the answer key.
Choice moments: every press the device took that has an earlier taken press in the same life (share of all taken presses stated).
Label, four ways: the earlier press was on the first / second input, and it was / was not followed by a rise.
Reader: one small net (one hidden layer of 64), the same for both windows, given the body's own last 8 or last 24 beats before the
choice; trained on the first two thirds of each body's choices, scored on the last third; bodies pooled. Also given: the same
reader with only the present level of the inside (does the level alone tell).
Reads counted: all four ways right; the hand right; the recovery right. Bars for "can be read": all-four accuracy at least .80
(chance about .25-.35); "cannot": under .50.
The kept valuers (end of life), at the choices of the last third: the mouth gesture as chosen, hand first against hand second -
the share of choices where the valuer prefers the input that works, overall and split by whether the earlier press had been right.
The forecaster looks one beat ahead and a hand's result comes 8 beats later: what it expects of the inside under each hand is NOT
measurable from what was kept, and is left so.
Forecast: 8 beats - hand under .6, all-four under .5; 24 beats - all-four over .8. The valuer prefers the working input at a coin.

## AU2-R result - at 8 beats the last hand cannot be read from what the body was given; at 24 it can; the kept valuer is at a coin
tools/results/au2r_read.json (24 bodies; 4,976 choices = 83% of all taken presses - the rest are the first press of a life;
scored on the last third of each body's choices, 1,665).
| what the reader is given | all four right | which hand last | did it recover |
|---|---|---|---|
| the body's last 8 beats (what it lived with) | **.44** | **.48** | .90 |
| its last 24 beats | **.85** | .88 | .95 |
| only the present level of its inside | .37 | .50 | .73 |
(commonest label .29.) By the registered bars: at 8 "cannot" (under .50), at 24 "can" (at least .80). The recovery itself IS
readable at 8 beats (.90 - the inside's level and its recent rise show it); what is lost is WHICH hand brought it. So the indirect
cues Astra asked about carry "I was restored" but not "by this hand".
The kept valuers, mouth gesture as chosen and only the hand changed (1,665 choices): they prefer the input that works in .49 of
choices (.50 after an earlier press that was right, .48 after a wrong one); they prefer resting the hand over either input in .18.
A coin, as forecast. What the forecaster expected of the inside under each hand: not measurable from what was kept (it looks one
beat ahead; a hand's result comes 8 later) - left unmeasured.
By Astra's rule: read at 24, not at 8 -> the window is widened, one run.

## AU3: the same body with 24 beats before it instead of 8 - one run (registered before the life)
tools/ask_body.py --window 24. Everything else as AU2 and the SAME seed (9995: the same worlds, the same lots): cost .05, world,
chooser, learning budget, hidden width, 12 bodies an arm, 6,000 beats, 10 splits. The 21-beat record of the integrated being is
not added. What grows with the window, stated: the first layer of each net takes 600 numbers instead of 200 (forecaster 43,000 ->
94,000 weights; valuer 54,000 -> 105,000), and each learning step costs accordingly; nothing else.
First judgment (last third; pressed twice in one life, the wiring the same at both presses, the device there and free at the
second): share of second presses on the same input after a press that was right, minus after a press that was wrong - per body,
both arms together (the hand's own result does not depend on the arm). Bar: at least +.15 with the 95% interval over bodies above
nil, AND presses on the working input at least .60 (AU2: +.02; .49).
Then, as fixed by Astra before the run: hand still blind -> stop, no more widening; hand alive, real and by-lot answers give the
same press -> the time threshold is passed, the next link is ear to hand; the real answer betters the hand but no more sounding
when stale -> uses a given cue, does not choose when to check; all three -> a first candidate, then a sealed transfer.
Measures 1 and 2 exactly as AU2. Beside, afterwards, from the kept learners: the valuer's preference for the working input with
the oldest 16 beats blanked (is the older past what it uses).
Forecast: the hand comes alive in part (the difference above +.15, working input about .6-.7, well under the scripted .9); the
answer still does not reach the hand; no more sounding when stale.

## Astra's reply 15 (2026-11-29): the unit of success is changed - and AU closes after the one 24-beat run
Her judgment: the research has moved, but there is no decisive evidence yet that intelligence has risen a step, and this is a fork
where local optimising begins. The strongest evidence of intelligence so far is still DV1 (45 of 48 bodies on the hand that
matters where the hand matters; none leaning so where the same results come anyway). AU1 is a script's proof that the world gives
a reason to ask; in AU2 the living body chose the working hand .49 and the answer changed the first press once in 240 splits.
If the 24-beat run succeeds, what is gained is "the result of the last act was carried to the next choice" - not "a being that asks
when it needs to".
The scene to aim at now: what worked yesterday fails at a device not met before; the being may try again at once or check first;
where it already knows it acts, where it does not it does something that can tell the outcomes apart; and when the evidence goes
against what it expected, it changes its next choice. The decisive moment is not the first sound made but the hand choice changed
BECAUSE of what was heard - and, one step further, fewer trials and errors when the means of checking is another sense.
Caps, taken over: (1) AU closes with the one conditional 24-beat run; if only the hand comes alive it is booked as the hand's; no
third memory organ and no voicing rule is added to the AU device. (2) From the next experiment a development device and a
transfer device are fixed as a PAIR from the start: what must differ in the transfer device is written before development begins;
better a device where the same principle must be checked by another gesture or sense than a lever with another face; the sealed
device is opened once, at the end. (3) When an integrated body fails, first look at the cost of MOVING an ability already shown:
the old being used its hand's results, the new hand-and-mouth body lost that first. If this repeats, the next priority is not a new
organ but that a being that has learned keeps its skill when it gains a new sense or gesture - the same thing as "the same ATANOR
from laptop to glasses". On consciousness: nothing so far lets one judge that there is felt experience; what can be tested is
whether, with the same present lack and the same thing before it, a past it could control and a past it could not make its
attention, checking and choice differ lastingly in a strange situation, across more than one act.
The unit of progress from here: not an organ, not some percent of error, not a room - "did one being, in a new condition, use its
own experience to make a judgment it could not make before".

## AU3 result - the hand is still blind with 24 beats before it: the information is there, the valuer does not use it. The AU line is closed.
tools/results/au3_window24.json, au3_read.json (the same seed, worlds and lots as AU2; 21 minutes; learners kept in probe-work/au3_state).
First judgment (last third; two presses in one life, the wiring the same at both; 24 bodies):
| | AU2 (8 beats) | AU3 (24 beats) | bar |
|---|---|---|---|
| same input again after a press that was right / wrong | .54 / .52 | .50 / .49 | |
| the difference | +.02 | **+.013 [-.031, +.057]**; 14 of 24 bodies above nil | at least +.15, interval above nil |
| presses on the working input | .49 | **.49** (bodies from .39 to .59; none at .60) | at least .60 |
NOT met, either part. By the reading fixed before the run: the hand is still blind -> the asking measures are set aside and no
further widening is tried. (For the record they were: sounding-first when stale, coupled minus shuffled -.011 [-.050, +.030];
first press after the real answer against the by-lot answer: the same in all 240 splits. Wholeness .71, deaths 132 / 150 in the
last third; breath .26 -> .09.)
My forecast (the hand comes alive in part, about .6-.7) was wrong.
What the kept record of THIS run says (same reading as AU2-R): a simple reader given the body's own last 24 beats names the last
hand and whether it restored the body in .83 of choices (hand .87); given the last 8 beats, .46. So in AU3 the body did have
before it what the choice depends on. Its valuer, the mouth gesture held and only the hand changed, prefers the working input in
.52 of choices (.57 after a press that was right, .46 after a wrong one - a trace in the right direction, far too small to act
on: the typical gap between two hands is .48 on a scale where it prefers resting the hand in .28 of choices).
So the two runs together separate what AU2 alone could not: at 8 beats the information was missing; at 24 it is present and
unused. The bottleneck of this small body is the learner that turns "what followed what I did" into a preference - the ME2 kind
of valuer (one number for each of 243 gestures, learned from what followed in the next 16 beats, by replay of everything lived
with equal weight) - not the window. This is the thing the integrated being did NOT have a problem with at the lever: there the
hand's result reached choice through the per-body record of scene 1 (onsets of each gesture's component against the change of
the lacks, per lag), not through a valuer of whole gestures.
Under Astra's caps: AU is closed here. No third memory organ, no voicing rule, no further window. What is booked: AU1 (the world
gives a reason to ask only when one's knowledge is stale, at a cost of breath of .05) stands as a world; no being has yet used it.
What it means for the next step is her third cap, now with a concrete case: an ability already shown (use of one's own hand's
result) did not come along when the body got a mouth and an ear and a different chooser. The cost of moving it is the next thing
to look at, before any new device.

## MV1: the cost of moving an ability already shown - the integrated being, as it is, at the AU hand device (registered before the run; one baseline)
Why this and not a new device (Astra's third cap, with AU3 as its first case): "its hand uses its own results" stood in the
integrated being (scene 1, DV1) and was absent from the first beat in the small hand-and-mouth body. Before anything is built, the
ability that stood is put into the new condition unchanged, to see whether it is still there. Nothing is developed here.
tools/device_move.py. s3_e with Astra's scene-1 record, one a body (the recipe of FQ0 and DV1), in the room body's lever cell with
AU1's hand device and no mouth: the working input brings +.30 eight beats later, the other -.10 fourteen beats later, busy 16;
which input works changes unseen every 150-250 beats; the device is away 50-100 beats after 120-200 there; the touch at the hand
(give / stop / nothing). 48 bodies, 6,000 beats, seed 9961. New to this being: a wiring that keeps changing, a cost for the wrong
input, a device that leaves.
Scripted check first (the stay-or-shift hand in this very body and device, 8 bodies, 1,500 beats): it must live and press the
working input well over .8 - if not, the device in the room body is wrong and nothing is run.
Judgment, the same as AU3's first one (last third; two presses in one life, the wiring the same at both): same input again after
a press that was right minus after one that was wrong at least +.15 with the 95% interval over bodies above nil, AND presses on
the working input at least .60. Also read: first press after a change right; deaths.
What each outcome would mean, written before: met -> the ability moves to a new condition with this being and this record; the
loss in AU2 / AU3 belongs to the small body's chooser, and the way on is to give THIS being the mouth and ear rather than to grow
a new small body. Not met -> the scene-1 ability itself does not survive a wiring that keeps changing and a device that leaves
(FQ0 already hinted: after a fault it mostly switched whatever the fault), and that is the thing to understand before any asking.
Forecast: met in part - the difference clearly above nil (the record re-found a swapped lever in scene 1), the working input
between .6 and .75; slow after each change (the record weighs old and new alike, forgetting by .995 a beat).

## MV1 result - NOT met: the integrated being's hand follows its own results only as a trace when the wiring keeps changing
tools/results/mv1_own.json (s3_e + Astra's scene-1 record a body; 48 bodies, 6,000 beats, 11 minutes). Scripted check beforehand, the
stay-or-shift hand in the same body and device (8 bodies, 1,500 beats): no deaths, working input .86 - the device is right.
| last third | integrated being + record (MV1) | small body, 24 beats (AU3) | scripted stay-or-shift | bar |
|---|---|---|---|---|
| same input again after a press that was right / wrong | .81 / .69 | .50 / .49 | | |
| the difference | **+.121 [.093, .148]**; 42 of 48 bodies above nil | +.013 [-.031, .057] | | at least +.15 |
| presses on the working input | **.52** (bodies .40 to .66; 5 of 48 at .60) | .49 | .86 | at least .60 |
| first press after a change right | .25 | | .00 | |
| deaths, last third | 436 | 132 / 150 (another body and drain) | 0 | |
Both parts of the bar missed: the difference is real (interval well above nil, 42 of 48 bodies) but under +.15, and the working
input is pressed barely over a coin. By the reading written before the run: the ability that stood at a fixed wiring (DV1: .88 on
the hand that matters) does not survive a wiring that changes every 150-250 beats, a cost for the wrong input and a device that
leaves. What is left of it is a lean: it repeats an input a great deal whatever happened (.81 and .69), and a little more after
it was restored. The scripted hand that merely shifts after one empty press gets .86 and never dies; the being dies 436 times.
My forecast (difference clearly above nil: yes; working input .6-.75: no) was half right.
Two things this settles for the road. (1) The loss in AU2 / AU3 was not only the small body's chooser: the ability was already
too weak to carry in the being that had it. "Give this being a mouth and an ear" is therefore not yet the way on - its hand would
not use an answer it cannot even use its own result for. (2) The common finding of the day, now in a third body: what was learned
is held too long. Lever (TC1: eight empty gives to halve), mouth (ME1: the old beat kept through fifty utterances), and here the
record that goes on repeating an input that has stopped restoring it. Astra's record forgets by .995 a beat (half in about 140
beats) and holds one average per gesture - enough for a lever swapped once, not for a wiring that turns every 200 beats.
Not concluded: that faster forgetting is the remedy. TR1 already showed "always fast" pays at the mouth; this is one baseline,
one seed, and the being here also met two other new things at once (cost, absence). No change was made. Booked as: the ability
moves as a trace, not as a skill.

## Astra's reply 16 (2026-11-29): one goal - "when the result I expected does not come, does that evidence change my very next choice"; hand = development device, mouth and ear = transfer device; AU's asking tests and window widening are closed
MV1's .81 / .69 is a usable clue (a trace of the result, not enough to live by); with change, loss and absence arriving together
in one seed the .995 forgetting cannot be named the cause. Fastest way: ONE split first, to tell where to mend. Device there, the
lever really gave under the hand, the being's record expecting recovery: from the same state and lots one branch is given the
expected recovery and the other has only that recovery left out. After the expected beat, read in order: did the forecast of
recovery for that hand go down -> did the order of preference of the two hands turn -> did the hand actually tried next differ.
Only if the forecast does not even go down is ONE memory rule opened (at the moment an expected event's time has passed, update how
far that expectation is trusted NOW - the record of the past stays true); if forecast and preference turn but the hand does not,
the place to mend is choice. Never both. Not to be written by hand: "no rise after 8 beats -> the other hand"; the starting point
and the expected time come from what the body felt and what followed before; a try that did not touch the device, a beat where the
answer may still come, a try whose expectation was low do not get the same counter-evidence. The pair "wiring unchanged, one
recovery missing by chance" is kept - a rule that shifts at every miss shows itself there. Bars at the hand stay MV1's (+.15; .60),
with the loss on a steady wiring and the number of real contacts until recovered after a change. Mouth and ear: once, after the
hand's rule is fixed, a new seed, no retuning; TR1's 5% cap kept.

## XP1: the split - when the expected recovery is left out, what changes: the forecast, the preference, or the next hand? (registered before the run; no rule is changed)
tools/expect_split.py. MV1's being, record and device, a new seed (9962), 48 bodies, 6,000 beats. From beat 3,000, every 120
beats, the whole life is saved (being, organs, record, world, all lots) and lived twice for 40 beats: once as it is, once with
the pending rise left out for the bodies that qualify. The life then goes on from the branch that was given. Check of the test
itself, in the run: two branches with nothing left out must be identical beat for beat (it was, in a smoke run on another seed).
A body qualifies at a split point if the device is there, it pressed the working input within the last 7 beats (the lever gave,
the rise is on its way), and its record expects more recovery from that hand than from the other (the lacks' change it expects
after this hand, minus after the other, under -.05). Found in the smoke run and said: the record's forecast for a hand contains the
body's own drain, so "expects recovery" can only be read against the other hand, not against nil.
This is exactly Astra's pair "wiring unchanged, one recovery missing by chance": nothing else in the world differs.
Read per event, at the beat after the rise was due, then per body (95% interval over bodies):
 step 1 - the forecast gap for that hand: less recovery expected in the branch where it was left out?
 step 2 - the record's order of the two hands at the body's present lacks: turned?
 step 3 - the hand it actually tries next (and, secondary, the next press the device takes): differs?
How it will be read, fixed now: step 1 nil -> the memory rule is the place (one missing recovery leaves the expectation as it
was); step 1 moves, step 2 nil -> the expectation moves too little to turn a ranking - still memory (how much one miss counts);
steps 1 and 2 move, step 3 nil -> choice is the place; all three move -> one miss already changes the next hand, and the weak
skill of MV1 lies elsewhere (in how long the change lasts, or in what happens after a real change of wiring).
Forecast: step 1 moves a little (one event among hundreds averaged, forgetting .995), step 2 nil or nearly, step 3 nil.

## XP1 result - one missing recovery lowers the record's expectation by a fifth, turns no ranking, and changes no next hand
tools/results/xp1_split.json (48 bodies, 6,000 beats, 12 minutes; 25 split points). The test itself: two branches with nothing left
out were identical beat for beat. Of 137 presses with a rise on its way at a split point, 43 (in 30 bodies) had a record expecting
more recovery from that hand than from the other by the registered margin (the expectation's quartiles over all 137: -.19 / -.06 /
-.02 / -.01 / +.12 - even where the hand has just worked, the record's lead for it is small).
| read at the beat after the rise was due | recovery given | recovery left out | effect per body, 95% interval |
|---|---|---|---|
| step 1: the lacks' change it expects after that hand, against the other hand | -.100 | -.081 | **+.018 [.009, .027]**; 19 of 30 bodies |
| step 2: its record ranks that hand first | .98 | 1.00 | never turned: 0 of 30 bodies |
| step 3: the hand it tries next is the same | .93 | .93 | **the same in every one of the 43 events** |
| secondary: the next press the device takes is the same hand | .88 | .88 | the same |
By the reading fixed before the run: step 1 moves, step 2 nil -> the expectation moves too little to turn a ranking; the place to
mend is MEMORY - how much one expected-and-missing recovery counts NOW - and not choice (choice would be the place only if the
ranking turned and the hand stayed). My forecast (step 1 a little, steps 2 and 3 nil) held.
Astra's own branch read literally was "open a memory rule only if the forecast does not even go down". It does go down - by 18%
of its lead. So this is the in-between case, and I say so rather than pick: the record notices the miss and files it as one more
sample among all it has; nothing about the miss being the very thing it was waiting for gives it more weight than any other beat.
What the split also shows about choice: where the record ranks a hand first, the being tries that hand next .93 of the time - the
record's order does reach the hand. So if the ranking turned, the hand would very likely follow.
No rule was changed. The 43 events with their record values are kept in the result file.

## Astra's reply 17 (2026-11-29): the memory rule is opened - one, for development; choice stays as it is; XP1 becomes the control, not the failure to beat
Her correction of my reading: in XP1 the wiring had not changed and one recovery was missing, so lowering the expectation a little
and keeping the hand may be exactly right; an 18% drop is no proof of "too little learned". What XP1 established: in the 43 chosen
events the presence or absence of one recovery moved the per-hand forecast, and did not move the record's ranking or the next hand.
The .93 agreement shows record and act go together; that a turned ranking would be followed by the hand is still open.
What to mend: keep "this hand restored me before"; update "does that relation still hold now". The long record stays; how well it
has been predicting the present enters the reading just before a choice - one change. A chance for an expectation to miss exists
only where the body really felt a cue and recovery was expected enough within a span; while it may still come it is unsettled; one
missing recovery is not subtracted over many empty beats; an answer that comes restores trust by the same principle; lower trust in
one hand does not make evidence for the other; the chooser decides what to do. `accepted`, the right hand and the time of a change
are for judging only.
The decisive test is not "shift after the first miss" but "part ways afterwards": from the same start, A = wiring kept, one
recovery missing; B = the wiring really changed. Up to the first miss the body has sensed the same, so the two are not required to
act differently there. After real contacts have brought different evidence: A takes the recovery that comes again and keeps or
regains the old hand; B lowers the lead of the hand that keeps missing and finds the working one sooner. Beats and real contacts
both written down. Life as a whole: MV1's bars (+.15; .60), and the loss allowed on a steady wiring fixed in numbers beforehand.
Old and new from the same start; where the ranking really turned, did the hand follow. Cap: one mending at the hand; if it passes,
one untuned evaluation on a new mouth-and-ear seed (a silent other against a late one); if it stands at the hand only, it is booked
as the hand's.

## XP2: one memory rule - trust in an expectation follows whether what was expected came (registered before any run with it)
The rule (tools/expect_trust.py), beside Astra's record and not inside it; her code is not changed or copied:
 - the cue: the give felt at the hand (the skin change TC1's reader picked without being told), with the hand gesture made;
 - the expectation: from the body's own past - the change of its lacks that followed such holds, beat by beat up to 20 beats (a
   running mean per body and hand). The span in which recovery is expected = the beats where that mean is at least half as deep as
   its deepest; "expected enough" = the sum over the span under -.05. No delay and no span is written in by hand;
 - settled once, when the span has passed: it came (the lacks changed by at least half of what was expected) or it did not;
 - trust in that hand moves a third of the way toward 1 or 0 (the one number of the rule, fixed here: three settled expectations
   change it by about 70%); it starts at 1; a hold where little was expected, or a gesture that took hold of nothing, settles nothing;
 - used only when the record is read for a choice: each hand's lead over resting the hand is scaled by the trust in that hand.
   It never raises the other hand; Astra's proposal and the being's chooser run as before.
The test (tools/expect_fork.py): MV1's being and device, seed 9963, 48 bodies, 6,000 beats, once with the rule and once without
(same seed; the two lives part as soon as they act differently - the forks compare like with like inside each life). From beat
3,000 every 250 beats the whole life is saved and lived three times for 120 beats: as it is (and it goes on from there); A - the
pending recovery of the qualifying bodies left out, wiring kept; B - the same recovery left out AND the wiring changed for them
(so that up to the first miss A and B have sensed the same). Qualifying as in XP1.
Bars, fixed now. With the rule:
 life - same input after right minus after wrong at least +.15 (interval above nil) and working input at least .60 (MV1's);
 steady wiring - presses on the working input, from the 60th beat after a change on, not lower than without the rule by more than .03;
 fork A (one miss, wiring kept) - over its next five real contacts the old (still working) hand at least .70, and not more than
   .10 under the life without the rule;
 fork B (real change) - share of real contacts on the newly working input over the 120 beats at least .10 above the life without
   the rule, the 95% interval over bodies above nil; contacts until the first press on it reported.
Reported, not gated: at the first miss, forecast / ranking / next hand in A and B (they should not differ from each other); in B,
at the first moment the trusted reading ranks the other hand first, whether the next hand tried is that hand.
PASS = all four. Then, and only then, the mouth-and-ear evaluation on a new seed, nothing retuned.
Forecast: fork B improves clearly (three falls in a row take trust to .3); fork A holds (.70 met); the life's working input rises
above .60; the steady-wiring loss is the bar I am least sure of - a hand whose rise is sometimes late or lost to the body's own
doing will be distrusted when it should not be.

## The roadmap is re-set to five gates (2026-11-29 evening; Astra, relayed by the founder; adopted) - tools/creator/ROADMAP.md
From "organs completed one by one" to "a being solving ever harder problems by its own experience". Gates: 1 a being that mends its
judgment by evidence against it (HERE); 2 the wordless problem solver; 3 learning from others and signals; 4 learning independently
through screen, speech and code; 5 a general researcher and companion living one life. The distinction that matters most, between
1 and 2: a method mended at the hand that also works at the mouth shows the DESIGN is general; of two beings with the same method,
the one with related experience solving a new problem sooner shows the BEING carried something - booked apart. Working rules: the
present hand experiment ends with the one run promised; an unseen problem is prepared apart by the one who builds worlds, sealed
during development; a bridge to screen and code is laid early; every result carries three lines - what the developer gave / what
the being got in its own life / what it carried to a new condition.

## The roadmap, amended the same evening (Astra, after rereading the old ATANOR; relayed by the founder; adopted)
The old demo did generalise narrowly (held-out contexts: next-token .132 against .119); what was missing was whether a part's gain
became a new judging ability of the one integrated being - the same border as now. Old = breadth, present = telling causes apart;
opposite weaknesses. One lesson kept: where one hand rule scores full marks, a more flexible ability cannot show. Change: the worlds
of higher gates are no longer closed until lower gates are passed. Two lines side by side - the PRECISE line (one promised
falsifying run at a time; the project does not hang on its scores) and the OPEN line (the same checkpoint being given a wider life:
hand, sound, an other, devices combined over many days, no right act taught per scene; watch for checking again by itself, reusing
an earlier act, reaching the same result by a new means, stopping once solved). An unexpected behaviour is then brought into a
narrow test (clone the moment, change only the information, compare with a being of another life, try a new device): wide when
looking, strict when claiming. One common test: two beings from the same code, the same time and compute, different lives, then a
new environment whose order of solving no developer set - which past experience cut which trial and error, and does the gain vanish
when that past is shuffled or removed.

## Astra's reply 18 (2026-11-29): the open line starts by putting a record on the let-loose space, whatever the hand experiment scores
The four behaviours named in the roadmap are NOT made into pass bars of an open life (a count of "checked again" can be a habit
taken for inquiry, and what we did not expect falls in none of the four); they are hints for finding moments to look at again.
First run: the being and the world as they are - no new reward, sense or rule; checkpoints before, after and on the way; the
record copies existing inputs and outputs; record on / off compared first on a short same-seed life. "What it did" is kept with
"what it had the chance to do" (an orb long on the screen that the body could not sense or move is not indifference); what the
body got and did = the being's record, where the orbs really were and whether it touched = the judge's ledger; staying still is a
valid observation. The first product is one life that can be gone back to, not a film of a success: at an interesting moment, fork
from the checkpoint before and change the one suspected relation. If nothing stands out, that is written down. And apart from
"it ran long": the first minutes of the second day - a being that lived there yesterday and one from the same start that enters
today, before the same orbs: does yesterday change what it tries first. Her line: the hand experiment tells whether our hypothesis
holds; the open life tells which hypotheses we have not yet made.

## OL1: the first open life - one day let loose, recorded, then the first minutes of a second day (registered before the run; nothing here is a pass bar)
tools/open_life.py. The viewer's let-loose space (16 x 16, no lack - the insides full and not draining - no task, six orbs that
roll three cells when walked or reached into), the room's reference being s3_q with its recipe, one body, nothing added.
Check done first (another seed, 400 beats): recording on and off give the same life (the same sha256 over every act and every
inner input).
Day one: 6,000 beats (run faster than its real tempo of five beats a second - practice time, said as such), seed 9971, orbs 9104.
Checkpoints at 0, 2,000, 4,000, 6,000 (the being file: mind and place memory - what the project has always called the being; whether
a life resumed from it goes on learning exactly as the unbroken life would is NOT established and is Astra's separate test).
Kept per beat - the being's record: its inner input, its gesture, a copy of its senses; the judge's ledger: where it and the orbs
were, whether an orb was in its picture, whether it stood facing one (a chance to push), whether it pushed.
Second day, first minutes: 8 starts (place and heading drawn once, the same for both), 300 beats each, the orbs where day one
began; once the being as it left day one (checkpoint 6,000), once the being as it was before (s3_q). Read side by side, start by
start: when it first pushes, pushes per chance, how much an orb is in its picture, how near it keeps, how it moves.
What can be said from this, written before: one mind and one newcomer are one pair, not a population - eight starts vary the
situation, not the being. A difference is a place to fork and look, not a finding. No difference is written down as that.

## A reading method kept for the open line (Astra, from integrated information theory; relayed by the founder 2026-11-29) - not a gate, not a reward
The question borrowed: what in this being really works as one piece - leave every part alive and split the causal link between
two of them; what disappears? It is NOT a computation of the theory's quantities and judges no felt experience. As a functional
reading, for the first unexpected behaviour found in an open life: from the checkpoint before it, (1) confirm the behaviour comes
again in the same world, and record what the one organ sent to choice; (2) change the world a little and see whether the whole
being adjusts; (3) in the changed world, let that organ go on computing but feed choice the RECORDED signal of the original life
at the same beats - after checking that in the original world this replacement changes nothing. If the familiar behaviour comes
again but the adjustment to the new situation is gone, that link, updated by what is happening now, was really needed there; if
nothing differs, a simpler sense-to-motor loop explains it. Showing one link is needed is far from showing one indivisible mind.
No "integration score" is ever made a reward. What would be a finding: a link that could be cut without loss before the being
lived, and that has become necessary for a new judgment after it learned something in its own life.

## OL1 result - a quiet day, and a place to look: the being that lived there stands still more and keeps nearer the orbs (one pair; not a finding)
tools/results/ol1_open_life.json; the day's record, the 16 episodes and four checkpoints in probe-work/ol1 (2 MB).
Day one (6,000 beats, 8 minutes): it moved on 44% of beats, walked 842 cells' length, visited 148 cells; an orb was in its picture
on 1,406 beats (23%); it stood facing one - a chance to push - on only 13 beats, and pushed 5 times (.38 of chances; first at beat
399); three orbs ended somewhere else. By thousands: pushes 1 / 0 / 0 / 0 / 3 / 1; legs still .15 / .22 / .36 / .44 / .18 / .21.
What it had the chance to do matters here as Astra said: with 13 beats of chance in a day, "it pushed five times" says almost
nothing about interest either way. It saw orbs a quarter of the time and rarely went up to one.
Second day, first 300 beats, eight starts, the same for both:
| | lived there yesterday | newcomer | start by start |
|---|---|---|---|
| mean distance to the nearest orb | 3.69 | 4.23 | lived nearer in 6 of 8 |
| share of beats with the legs still | .31 | .14 | lived stiller in 7 of 8 |
| share of beats moving | .55 | .68 | |
| beats facing an orb (chance to push); pushes | 68 (52 of them in one start); 9 | 8; 6 | |
| orb in its picture (beats of 300, mean) | 120 | 110 | |
Nothing here is a finding (one mind against one newcomer; eight starts vary the situation, not the being). What it gives is a
place to fork and look: after a day in a world that asks nothing, the being stands still about twice as much. Readings that would
tell apart what that is - (i) it has learned that moving brings nothing here (the same stillness should then appear in an empty
space without orbs after such a day); (ii) it keeps near things it has met (then the stillness should sit near orbs and not
elsewhere); (iii) the place memory of the day pulls it to familiar cells (then starts in cells it never visited should differ).
None of these was run. No behaviour stood out strongly enough to call for the replay-link reading yet.
Three lines: what the developer gave - the space, the orbs' physics, nothing asked. What the being got in its own life - a day
of its own choosing, 5 pushes, a record and checkpoints. What it carried to a new condition - possibly more stillness and
nearness on the next day; not established.

## XP2 result - NOT met: the one memory rule changes nothing in the life; the fork that was to decide is too thin to read
tools/results/xp2_old.json, xp2_new.json (the same seed without and with the rule; 48 bodies, 6,000 beats each; 16 and 21 minutes).
| bar | without the rule | with the rule | met |
|---|---|---|---|
| life: same input after right minus after wrong (at least +.15) | +.105 [.075, .136] | **+.100 [.070, .131]** | no |
| life: presses on the working input (at least .60) | .505 | **.490** | no |
| steady wiring (not more than .03 lower) | .582 | .584 | yes |
| fork A, one miss, wiring kept: old hand in its next five contacts (at least .70; not more than .10 lower) | .91 (16 forks read) | .87 (9 read) | yes |
| fork B, real change: contacts on the newly working input (at least +.10 over without, interval above nil) | .29 (5 read) | .30 (5 read); difference +.01 [-.26, +.27] | no |
Two of five; PASS needed all. XP2 fails.
What the forks could and could not show. At the first miss, in both lives and both forks, the record still ranks the old hand
first in every event and the hand tried next is the old one (.94-1.0) - as XP1. In fork B with the rule the trusted ranking did
turn within the 120 beats in 3 of 5 events against 1 of 5 without, and where it turned the next hand tried was the other one in
half of them - the direction the rule was meant to give, in numbers too small to carry anything. Most forks could not be read at
all: 11 of 27 (without) and 3 of 12 (with) bodies died inside fork A's 120 beats, and 22 of 27 and 7 of 12 inside fork B's. A
window of 120 beats in a device where this being dies about every 220 beats was a fault of my design of the test.
Why the rule did nothing in the life, from its own book: the trust settled "came" 4,942 times and "did not come" 4,895 times -
half and half, in the life without the rule exactly the same (4,973 / 4,887). The body presses the two inputs about equally, so
each hand's holds are answered about half the time and BOTH hands' trust sits near .4. Scaling two small leads by the same factor
turns no ranking. The rule answers "does this hand's relation still hold" correctly and equally for both hands, because at this
device the being never held a hand long enough for one of them to earn trust. The weakness is upstream of the rule: there is
hardly a lead to trust or distrust (XP1: the record's lead for a hand that has just worked is small in most cases).
My forecast (fork B improves clearly, the working input rises above .60) was wrong on both counts; fork A holding was right.
Under the cap (one mending at the hand): used. The state is left as it is; no third correcting rule is added to this device and
no evaluation at mouth and ear is opened, since the hand did not pass.
Three lines. What the developer gave: one rule beside the record (trust in an expectation follows whether it came), with its
cue and span taken from the body's own past. What the being got in its own life: nothing that showed - the same .49-.50 on the
working input, the same deaths. What it carried to a new condition: nothing; not tested, the hand did not pass.

## Astra's reply 19 (2026-11-29): the hand device is closed; the open line first asks "is it as still in an empty space"
XP2 stands as not met: the rule did not better the life. Kept: "this rule did not improve the life"; withheld: "we know why the
being cannot use new evidence" (five forks a condition, many bodies dead before). The one-at-a-time reading of loss / absence /
rewiring is a good design but any answer would lead back to mending the same lever - left open in the ledger, not run.
In OL1 the value worth following is not "it pushed five times" (13 beats of chance in 6,000) but "the body that lived there moved
less the next day" (legs still .31 against .14, the same direction at seven of eight starts) - a change we neither taught nor
scored. One more board: the same comparison with the orbs taken away. Main measure the one already used, the share of beats with
the legs still: how (lived minus newcomer) differs with and without orbs; the four values per start kept as they are; also read
before the first contact with an orb (stopped by bumping or stopped before touching), and whether neck or gaze still move while
the legs are still. Narrow reading: a difference that stays in the empty space = "less moving overall after the experience"; one
that shows mainly with orbs = "the change depends on the present scene"; neither is interest, boredom, skill or consciousness;
if it vanishes, the first observation is kept as it was. After this board the next priority is not taking causes apart but
DIFFERENT LIVES: from the same starting mind, the same time lived in the space with orbs and in the empty one, then both put before
the same new arrangement - "what did it live through, that it acts differently before something not met".

## OL2: the same first minutes with the orbs taken away (registered before the run; nothing is a pass bar)
tools/open_life.py --noorbs 1. The two beings of OL1 (checkpoint 6,000 of the day lived; s3_q as it was), the same eight starts
and headings, 300 beats, the same space without any orb. Nothing added to being or world. Read with OL1's episodes: per start
the four shares of beats with the legs still (lived / newcomer x orbs / empty), and (lived minus newcomer) in each world; in the
world with orbs also the share before the first contact (the first beat it stands within reach of an orb); while the legs are
still, the share of beats the neck turns or the hand reaches.
Forecast: the difference stays in the empty space (I think the day taught it that walking brings nothing here, orbs or none).

## Astra's reply 20 (2026-11-29; the founder: "break through"): the next large piece of time goes to ONE reproducible case of "no code was changed, and because of yesterday's life it did something new better today"
Her judgment: half of the worry is right - the step from "records experience and forecasts outcomes" to "uses that experience to
choose a better question or act in a new situation" is not yet made; knowing better where the wall is is progress, not having
crossed it. But not circling either: DV1 parted own-doing from what comes anyway; XP2 honestly dropped a rule we thought promising.
AU / MV / XP shared one hand device, so their failures are NOT several independent proofs of a limit of the whole being.
Theories of consciousness are worth a companion study, not the main line: intelligence lacks "did yesterday's experience cut
today's trial and error at a problem not met" (testable without settling any theory); the other lacks "does an experience leave a
lasting state that bears on later perceiving, remembering and acting together". The mistake to avoid most: inventing another
inner score (a phi-like score or a "core" after the trust score gave no answer).
The next question, larger: finish OL2 briefly and do not dig for weeks into "why did it move less". Then INDEPENDENT beings from
the same start, the same time in different lives, all put before the same new arrangement - e.g. one could move orbs by its own
gestures, the other saw similar movements it could not control; then both can really move orbs in an arrangement not met; with
the chances of contact matched, does the one with the experience reproduce the effect in fewer tries, or change its way of
checking sooner when the effect changes. "Moved less" = a difference in behaviour; "found the new relation sooner because of its
own experience" = transfer. Only after such a behaviour is seen is a memory signal replayed or a link split.
The turning line fixed now: if independent transfer tests of this kind repeatedly show no gain, the default is no longer to mend
worlds or sensory cues - the question becomes, at the level of the architecture, whether the present structure can learn a
RELATION usable in another situation at all, beyond remembering pairs of concrete gestures and outcomes.

## Astra's reply 21 (2026-11-29): there are precedents for each of the three abilities - and a structural hypothesis from them
(1) Keeping or changing a judgment by the STRENGTH of counter-evidence: chimpanzees kept their first choice when the new evidence
was weaker than the old and changed it when stronger, also when the first evidence itself was undermined (Schleihauf et al.,
Science 2025, doi 10.1126/science.adq5229). So keeping the hand after one missing recovery (XP1) is not a defect in itself; the
better question is when the same miss becomes strong counter-evidence (a device that often fails to answer against one that
almost never does). How surprising a cue is and which rival account it supports are separate things.
(2) Checking first when one has not seen: apes looked into the tubes more often when they had not seen the hiding (Call &
Carpenter, Animal Cognition 2001). But they could already see, look and choose; AU2's small body had to join voicing, hearing and
the hand at once and was weak even at using its own hand's result - a harder developmental test, not the same ability failed.
(3) Solving a problem not met sooner after many problems: Harlow's learning sets (monkeys came to be right from the second trial
on, after one outcome with objects never seen), reproduced in a recurrent network whose slowly learned weights make a fast inner
state for the problem at hand (Wang et al., Nature Neuroscience 2018, doi 10.1038/s41593-018-0147-8) - with reward, a family of
tasks and much repetition given by the researchers; not one body in an open world with few experiences.
The structural hypothesis (a rival account, not a verdict): what was needed may be a place where "the rule learned over long" and
"the provisional judgment about now" change at DIFFERENT speeds - "at such devices what my act brought tells me what to do next"
must stay; "the left one seems to work now" must turn in two or three experiences. One average per hand holds both: updated slowly
it turns late, updated fast it shakes what should stay (TR1 and XP2 both showed exactly this).
Her recommendation: do not reopen the lever; beside the open life put ONE Harlow-type comparison - beings from the same start,
the same time and a like amount of sensing and acting; one kind lives many situations that look different but share a reusable
relation between its own act and the outcome, the other lives paired experience where that relation does not carry; then the same
device not met by either; read not the first try but how the second and third differ after one first outcome. As a research
control a small recurrent learner with the same observations, body outcomes and budget: if only the control transfers, the being's
representation or updating is to be re-examined; if both fail, first ask whether history, senses and sample size could have solved
it at all; if only the being with the related life learns faster - the first evidence of transfer at the level of the being.

## OL2 result - the difference is gone in the empty space: the change depends on the scene before it (my forecast was wrong)
tools/results/ol2_empty.json (the same two beings and eight starts as OL1's second day, 300 beats; orbs taken away).
| share of beats with the legs still | lived there | newcomer | lived minus newcomer | starts where the lived one is stiller |
|---|---|---|---|---|
| with orbs (OL1) | .31 | .14 | **+.17** | 7 of 8 |
| empty space | .26 | .30 | **-.04** | 3 of 8 |
By the reading fixed before: the difference shows with orbs and not without -> "the change that came with the experience depends
on the present scene". It is not "less moving overall". I had forecast the opposite (that the day taught it walking brings
nothing here, orbs or none).
Read the four values the other way and they say something plainer: the newcomer stands still .30 of the time in an empty space
and only .14 when orbs are there - the things in the space set a newcomer moving; the being that lived a day among them stands
about as still with them (.31) as without (.26). While its legs are still, the newcomer among orbs turns its neck on .25 of
those beats and reaches with the hand on .34; the lived one .05 and .09. Before the first contact with an orb (only three starts
where both could be read): legs still .55 against .08.
So the first description "it moves less after a day" becomes: orbs stir a body that has not lived with them and no longer stir one
that has. That is still one pair of minds, eight situations - a description, with no word on interest, boredom or skill, as
agreed. And it carries the confound Astra named: a day lived WITH orbs and simply a day lived are not parted here.
As agreed, this is not dug further. The record, the 32 episodes and the checkpoints stay.
Three lines: what the developer gave - the same space with and without orbs. What the being got in its own life - one day among
orbs. What it carried to a new condition - before the same orbs the next day it is no longer set moving by them as a newcomer is;
one pair, not established as an effect of the orbs rather than of the day.

## Astra's reply 22 (2026-11-29): raising it as a digital infant - does experience change how fast the same being learns the next problem
Clumsy on the first day is not failure; long lived is not developed - which experience changed the next learning must be shown.
A newborn does not start knowing nothing of its body (rooting differs for its own hand against another's finger: Rochat & Hespos):
giving the being the feel of its own movement is fine, deciding for it what the movement changes in the world and when it is of
use is not. The orb board is closed well (+17 points with orbs, -4 without: an observation that breeds hypotheses). "30% of the
gate" has no denominator and is dropped from reports: the position is "learning of act and outcome seen under fixed conditions;
faster learning at a new problem not yet tested".
Her decisions for the learning-set comparison: (1) no new organ - the same body, two histories of growing; the control also acts
and changes outcomes by its own doing (all-random outcomes would mix "learned a common relation" with "learned my doing is no
use"); the two histories differ, as narrowly as can be, in whether a relation could be used again across problems. (2) By script
first: the body can tell the two things apart by its own senses, can take either, feels the first outcome before the second
choice; the sides change between first and second, so that repeating the hand just moved parts from choosing again the thing just
learned. If the check fails the device is mended before any test of the being. (3) Main measure: the SECOND choice at a problem not
met, split by a good or a bad first outcome; the third is secondary; beside it a small recurrent learner with the same senses and
budget, and the plain script "keep what restored, leave what did not". (4) Growth is recorded on the way: checkpoints are cloned
and given new problems of the same difficulty, and the test's experience is not fed back into the life - so that one can see WHEN
one experience began to be used for the next choice.

## HL1: the learning-set comparison (registered here; the device check was run just before this text was written - it tests the device, no being chose)
The device (tools/pair_world.py), in the being's own lever cell: two things of different colour stand two cells ahead, left and
right; the first hand gesture takes the left one, the second the right one; one of them restores the body (+.30, 8 beats later;
the other brings nothing); the device is busy 16 beats; after the outcome's beat the next choice is set out. A problem is six
choices with one pair of things; then another pair. Twelve looks: eight for lives, four never shown before the test.
Two lives, the same body, time and device; they differ in one thing only:
 OBJECT life - through a problem the same THING restores; the two things change sides by lot between choices.
 SIDE life - through a problem the same SIDE restores; the two things change sides by lot between choices.
In both the body acts, both sides are worth taking half the time, the same rises can be earned by following the relation that
holds, and each has a relation that can be used again in the next problem - a different one. So the comparison is not "taught
against untaught": each life is the other's control, and the test has two forms - a problem where the THING stays (sides exchanged
between the first and second choice) and one where the SIDE stays (things exchanged). The being as it was before either life is
read on both as well.
Device check (tools/results/hl1_check.json; s3_e's body and organs, no being choosing):
 - telling apart by its own senses: with nothing changed its picture does not change (.0) and its inner input changes by .0003;
   with the two things' sides exchanged the picture changes by 19.8 (of 255; the things fill 19% of it) and the inner input by
   .070 - some 270 times the still level;
 - taking either: scripted hands took left and right about equally (537 / 531);
 - the first outcome is felt before the second choice in every case (1.00);
 - what solves which test (second choice right; 180 second choices a cell):
   | | hand that keeps the THING that restored it | hand that keeps the SIDE | by lot |
   |---|---|---|---|
   | test where the thing stays | 1.00 | .00 | .46 |
   | test where the side stays | .00 | 1.00 | .49 |
 PASS: the two tests are solved by two different relations and by nothing else; a hand repeating itself fails the first.
The lives, to be run next (not yet run): independent beings - every one its own process, its own mind and record, from the same
start (s3_e with Astra's scene-1 record) - 8 an OBJECT life and 8 a SIDE life, 6,000 beats; at beats 0, 2,000, 4,000, 6,000 the
whole life is saved, given 12 problems of unseen things in each test form, and restored, so that the test leaves nothing in the
life. Main measure, per being: second choice right, after a first that was right and after one that was wrong, on the test whose
relation its life had against the other test. Read as a double split: OBJECT-life beings better on the thing-test than SIDE-life
beings, and the reverse on the side-test, each with its 95% interval over independent beings above nil; and each against the same
being at beat 0. Beside: the small recurrent learner with the same inner input, outcomes and beats; the two scripts above.
Forecast, written before any life: the SIDE relation will be picked up (Astra's record holds a hand's average and re-found a
swapped lever in scene 1) - weakly, as MV1 showed; the OBJECT relation will not, because the record that proposes hands is given
the body's lacks and gestures only and never what the eye sees, and the being's own chooser found nothing at the lever without
that record (DV1: 1 of 48). If so the result would say where the wall is in the architecture: what the eye tells apart does not
reach the place where "what followed what I did" is kept.

## Astra's reply 23 (2026-11-29): HL1 goes ahead as "object life / side life", as one research bundle without stopping for approval; a shortcut to be closed first
The design is kept (both lives act and earn, each has a rule worth learning across problems; no control with the good thing
redrawn every choice). But the script table's 1.00 / .00 also shows a shortcut that needs NO EYE: if the sides are always
exchanged between first and second choice, "after success take the other hand, after failure the same hand" solves the thing-test.
So the test must contain exchanges the body cannot foresee: success / failure x exchanged / kept, balanced; test form, exchange
and thing identities never given to the being. And the picture changing by 19.8 shows only that a change of scene can be sensed -
whether WHICH thing went WHERE is kept in the eye's output is to be read apart.
The recurrent control starts with three hand acts (rest / first / second); same observations and outcomes at the same beats, no
labels; beats, choices and completed problems all reported. A control with three acts succeeding alone does NOT show the being's
memory structure inferior (finding the hand among 90 gestures costs too): only if a result is to justify a structural change am I
to add a control under the same 90-gesture contract, or a reading where both models are given the same trajectory.
6,000 beats is the first judgment, fixed; checkpoints 0 / 2,000 / 4,000 / 6,000; the axis carries beats AND problems completed.
The unit is the independently grown BEING - problems and checkpoints of one being are not counted as beings. Main result: the
double split by history; first outcome good and bad kept apart; with 8 a kind a wide uncertainty is left open as such.
Her table of outcomes, fixed before: both lives ahead on their own relation, also under unforeseeable exchange -> related past
experience changed how a first outcome is used at new things (first evidence of transfer within a family of tasks). Side learned,
thing not, three-act control alone succeeds -> solvable by a simple motor system at this budget; in the being, search for the act,
visual representation and the link to memory all stay candidates. The eye's output keeps the correspondence AND a control matched
in motor chances solves it, but the information is gone in the being's record of outcomes and its preference -> counted as the
first case for a structural review (whether the sense just before an act and the outcome after it are joined in one experience).
Both fail -> unsolved at this budget and input; neither length nor structure is concluded. And: the eye is NOT wired into the
record now - "the record beside has no eye" is a fact of code, "nowhere in the integrated mind can the thing-relation be used" is
what HL1 is run to find out.

## HL1 amended before any life (the test)
At each checkpoint, per test form, 12 problems of things never shown, three choices each; between the first and second choice the
two things change sides in exactly half of the problems, in an order drawn afresh for each being, checkpoint and form, that the
body has no way to foresee; between second and third by lot. Read per being: second choice right, by first outcome (right / wrong)
and by exchanged / kept; "took the same thing again" and "took the same side again" both kept, so that a being following the
thing shows as same-thing in both exchanged and kept problems, one following the side as same-side in both, and the eyeless
shortcut (other hand after success) as right when exchanged and wrong when kept. A problem in which the body dies between its
first and second choice is left out and counted.
Independent beings: object life seeds 9201-9208, side life seeds 9301-9308; s3_e with Astra's scene-1 record, the recipe of DV1.

## Astra's replies 24 and 25 (2026-11-29), kept for the reading of HL1 - a hypothesis of structure and a review of the code (no result was seen by her; no code of the running lives is changed)
Central hypothesis: within one life three times must work together - the last few beats (what was sensed before acting, what was
done, what really changed: so that a late outcome is not credited to whatever was done last); the span of one situation (a
PROVISIONAL judgment that one decisive experience may change); the whole life (the way experience is read, which must survive
while the provisional judgment is mended). Not three new modules: a standard for telling how far each function already exists.
What is to be learned over a life is not a developer's slot ("object id", "side rule") but which differences of sense and act
have again and again told outcomes apart. No result makes "a bigger model" the default.
Her decisions by outcome of HL1: double split holds -> the core is FROZEN, no organ added, the range of transfer is explored;
side only, controls with matched motor chances solve both -> read whether the eye's output keeps "the thing I just took has
moved"; if it does and it is lost in the memory of outcomes, ONE link is opened (the sense just before an act joined with the
outcome after it) - no object tracker; the record holds what is needed but the choice stays -> the memory organ is left, the
chooser is studied (candidate's forecast, preference, act: where does it first not respond); both fail or chances differ much ->
no verdict on the structure. After HL1 three scenes: experience speeds learning (HL1); experience changes the way of CHECKING
(no order of checking given); a relation learned in one medium used in another (screen, small program).
Her review of the public code (fixed copy 121806a):
 - the core's memory of recovery writes the sense and act of the beat the rise is felt - for a press 8 beats earlier that is not
   the press's own sense and act (a "trail" path exists, conditional);
 - the per-body hand record that carried DV1 / MV1 is handed the earlier pick, the two lacks, whether to re-choose and the allowed
   acts - no feature of the eye. The two memories hold different halves: the core sees but ties a late recovery weakly to its
   moment; the hand record ties act and delayed outcome but does not see;
 - a fast inner state h (a recurrent cell fed by sense and last gesture) exists in the mind and is OFF in the being as built;
 - between preference and act stands a gate (re-choice only when `again` holds, then random tries): "which candidate led / could
   it change then / what was done" should be logged on the same beat before any organ is added;
 - the being file does not hold the replay of the value learner, the present h, or optimizer states: loading it is not resuming
   the same learning.
 One point bears on HL1 as built: the things change sides one beat AFTER the outcome's beat, so at the moment of recovery the
 picture still shows the arrangement of the choice - the core has an opening there. So HL1 is worth seeing through as it is.
Her first candidate if a structure is changed: not an object memory but one common path by which a single experience changes the
next choice while what was long learned stays - testable cheaply with the existing h: clone a being with related experience, hold
the long weights, let both live the same first act and outcome, and before the second choice let one use the provisional state
updated by that first experience and reset the other's to before it.
My note for the analysis: the running lives log choices and outcomes, not the three values at the gate; if the result calls for
it, that log is added in a follow-up run, not read into these.

## HL1 result - both fail: neither the being nor the recurrent control learns either relation in 6,000 beats; the eye's output does keep which thing stands where
tools/results/hl1/ (16 independent beings), hl1_read.json (with the control), hl1_gru_object.json, hl1_gru_side.json (8 + 8 independent
recurrent learners, three hand acts), hl1_eye.json. Each life about 330-340 choices and 55-57 problems in 6,000 beats.
Second choice right at things never shown, at beat 6,000 (unit = independent being or learner, 8 a cell):
| | object-test: object life / side life | own minus other | side-test: object life / side life | own minus other |
|---|---|---|---|---|
| the being | .46 / .42 | +.04 [-.08, +.17] | .48 / .51 | +.04 [-.08, +.14] |
| recurrent control | .46 / .42 | +.04 [-.08, +.17] | .57 / .47 | -.10 [-.20, +.01] |
No double split in either, at any checkpoint (2,000 / 4,000 / 6,000 all inside chance). Against itself at beat 0, no cell gains
in more than 4 of 8. In the life itself, right in the last third: being .49 (object life) / .50 (side life); control .48 / .53;
and the share right does not rise from the first to the sixth choice of a problem for either - they do not learn the relation
WITHIN a problem, let alone across problems.
What both do instead: repeat the same side about 70-80% of the time whatever the outcome; this is what makes the side-test look
like "after right .74, after wrong .22" - a habit, not use of evidence (the same pattern in "took the same side again" after right
and after wrong: .74 / .75 for the being, .75 / .58 for the control).
The eye (hl1_eye.json): from the being's inner input alone, readers trained on the eight looks of the lives name which of the four
NEVER-SHOWN looks stands on the left .94 of the time, and tell whether the two things changed sides 1.00 for unseen things. So
WHICH thing stands WHERE is kept in what the eye hands on. The information is not lost at the eye.
By Astra's table fixed before: "the being AND the control both fail" -> unsolved at this budget and input; neither length nor
structure is concluded. Read, as she asked, whether history, senses and sample size could have sufficed:
 - senses: yes - the eye's output carries both the look and the exchange;
 - history: about 55 problems and 330 choices a life. Harlow's monkeys took hundreds of problems; Wang's recurrent learners were
   trained over very many episodes. The control here learns from the change of its own wholeness alone, 340 times - far below
   what any learner in the precedents had;
 - motor chances: matched (choices 323-351 for the control, 328-335 for the being).
So the plain reading: 6,000 beats is too short for EITHER kind of learner to find a relation that changes every six choices - the
being's failure here does not single out its structure. My forecast ("side learned weakly, object not") was half wrong: the side
was not learned either.
One thing this run does settle, and it is new: within a problem (six choices with the same relation) neither the being with
Astra's record nor a fresh recurrent learner improves at all. That is the same weakness the hand device showed (MV1 .52, XP2 .49):
a relation that holds for only ~100 beats is not taken up at all. The learning set was asking for the second step before the first.
Three lines. What the developer gave: two lives that differ only in which relation can be used again; unforeseeable exchange in
the test; a control of the same senses and budget. What the being got in its own life: ~55 problems lived; no relation taken up,
even within a problem. What it carried to a new condition: nothing measurable (no double split, no gain against itself).

## Astra's reply 26 (2026-11-29): change the structure now - a two-speed event memory, joined to the real body at the six-choice world
She withdrew her own priority (6 / 30 / 60 first): more time is not shown to be the answer by two failures. She built a CPU prototype
(synthetic senses, two hands, the outcome handed over at the end of a choice): the SLOW part learns how well a past act, its outcome
and the change of senses since then foretell the outcome of the act now; the FAST part is the last single event, replaced at once.
On unseen pairs, second choice right with the first outcome kept / with the same first outcome flipped: object life .741 / .295,
side life 1.00 / .00 (16 seeds, 55 problems, 330 choices each; then weights fixed). She marks its limits herself: designer-made
feature (the change between two senses), the outcome handed over, two hands, random acts while learning; not comparable to HL1's .46.
The decision handed to me: take 30 / 60 off the main line; join this memory to the body of the present six-choice world - catch
the eye's actual output and the hand component when a gesture begins, keep the outcome attributed from the body's own lack changes,
and at the next choice read the present senses with that one event to compare what the hand candidates foretell for the insides.
The judge's object number, the moment a choice is taken and the right answer must NOT stand in for that link. Two judgments: at a
problem not met, does one first outcome make the second choice better; and in an identically grown body, does shuffling only the
last event take the gain away. If both stand, the next investment is moving the same memory to other gestures and senses.
Note: the WP1 tools (tools/wp_life.py, tools/wp_gru.py, with the two alignment fixes she asked for) were built and their smoke run
stopped when this reply came; they stay unrun. Her prototype file lies under the folder this work does not touch; it was not opened.

## EM1: the two-speed event memory in the real body (registered before any life)
The organ (atanor_os/emerge/event_memory.py), at the motor-candidate seat in place of Astra's scene-1 record; nothing else of the
being changed. FAST: the last settled event - the being's inner input (what its eye and insides handed on) on the beat before a hand
gesture began, the hand, and the outcome. The outcome is what the lacks did after that start, counted over the span the body's own
past shows recovery comes (the mean lack change after a hand began, per lag up to 20; the lags at least half its deepest); settled
as soon as that span has passed. SLOW: a small learner (two layers of 64) given the present inner input, a candidate hand, the
fast event and the difference between the present input and the event's, trained to foretell a start's outcome, one step (with a
replay of the last 400) each time an event settles. At a choice, ONLY if the being's own pick uses the hand, the organ proposes the
same gesture with the hand it foretells better. No object number, no taken-choice signal, no answer reaches it.
Device and lives as HL1 (six choices a problem), alignment checked in the run (presses where the arrangement seen at the choice was
not the one taken: 0 in the smoke run). Independent beings: object life seeds 9501-9508, side life 9601-9608, 6,000 beats.
Tests at beats 0, 3,000, 6,000 (fewer than HL1's four, to keep within the time; said here): the slow learner held fixed; 12 problems
of never-shown things per form, three choices, exchange between first and second choice in exactly half, unforeseeable; one idle
beat after the new things are set so the first choice sees them. At every problem, right after the first press, two branches from
the same saved life: OWN (the organ keeps the event it just lived) and SHUFFLED (at the second choice the organ is handed an event
drawn from another time of the same life). Read the second press.
Judgment 1 (at 6,000, per being, its own life's test form): second choice right with OWN above .5, interval over the 8 beings above
nil; and with first right / first wrong kept apart. Judgment 2: OWN minus SHUFFLED above nil, interval over beings above nil.
Both on the own-relation form for both lives. Beside: HL1's beings (Astra's record) at the same device as the earlier baseline.
Forecast: the side relation passes both (the hand is in the event and in the candidate); the object relation, which needs "the
thing I took has moved" from the eye's difference, I am unsure of - perhaps above chance but weakly.

## Astra's reply 27 (2026-11-29, while EM1 runs; she read the code, ran nothing): what to read in EM1, and the next path
(1) For EM1 the thing to know first is WHICH event the organ held at the second choice: the world takes a press whenever the
device is free and a hand is held, while the organ opens an event only when the hand component BEGINS; so the judge's first press
and the body's first event can differ, and the test branches right after the press. A changed second hand shows "the content of
recent memory moved the act"; "BECAUSE of the first outcome" needs that the event holding that outcome was settled and read before
the second choice. My note: em_life does not log this; it is read in a short diagnostic after the runs, not changed mid-run.
(2) The tangled part of the code is the end of choosing (proposal -> self.cur -> credit -> random tries -> gesture mapping -> later
paths may rewrite act or self.cur): first make proposal / choice / execution explicit and show in one place what each learner
credits - not delete behaviour rules. (3) First target for removing duplication: the life loop of the experiment tools (pair_life,
em_life: body, choose-act-sense, death, save / restore, rewiring after restore); the common boundary is "what was executed and
observed"; accepted as behaviour-preserving if the same seed gives the same first death, the same next act after a restore and the
same next learning update.
The moment to aim at, shortest: at an unseen device the being that has just checked acts at once, one without that evidence checks
first; flipping one answer changes the next act; at another device with another means of checking, past experience cuts trial and
error. Fastest path: reuse AU1 - (i) can it use an answer (one answer given free at the same moment of the same being; does the
first hand differ rightly after the sound is gone); (ii) does it get the answer when needed (sounding when stale vs just checked,
and wholeness with the breath cost; answers shuffled at the same rate take the gain away); (iii) does the past cut learning of a new
means. One capability change only: the fast event also keeps the short change of senses an act opened (EM1 keeps x_after unused),
read in foretelling other gestures' outcomes too. Precedents: Wang 2018, Call & Carpenter 2001, Daw et al. 2011 (a device where
"always ask", "repeat the last success" and "react to the answer sound" give different predictions). Not yet a demonstrated moment.

## Astra's reply 28 (2026-11-29, while EM1 runs): what to resemble in people, and where the code narrows the answer
Principle: resemble the CONDITIONS that let people act intelligently, choose the means to suit the device. Kept because they are
the vision: wants from the body's own needs; telling lived from seen; yesterday's experience carried into today's judgment across
bodies. Tested, kept only if they cut trial and error at unseen problems at the same lived budget: fast and slow memory, curiosity,
attention, forgetting, replay in sleep. Device strengths used freely: exact save, docking, time stamps, compute when needed.
Efficiency counts both the cost of a beat and the cost of a life until a new ability. A rich body may be given; an answer must not
be wired in. Human-level intelligence, human-like character and consciousness are judged separately.
Her reading of the code (adb6459a; s3_e/mind.pt opened on CPU):
 - kept: the body contract and whole() (1 - mean squared lack) as the starting point of what matters; core.keep() storing relief
   with the senses and gesture of the moment (s3_e's innate relief, core.rel_inn, sums to 0 - grown weights and memories are an
   inherited ability, booked apart); EM1's function (keep what was long learned, mend by the evidence of now), not its two-hand form;
 - narrowing: Going.own_goal() - when a lack passes .3 the being aims at the PLACE where that channel was best; the strategy "the
   answer to a need is somewhere to go" is a designer's, on by default in s4_kin; to be kept as one candidate, so that listening,
   using the hand or asking may compete by experience;
 - EM1 holds the scope of the question: only when the being already chose to use the hand, hand 1 against hand 2, an event opened
   when the hand component begins, outcome within 20 beats. If it passes it shows "recent experience improved which of two hands";
   finding another means of getting information cannot be tested by it. The world's good_obj / good_side are used only for the
   rises and the scoring, never as EM1's input;
 - ONE JUDGE broken: EM1 learns the SUM of the lacks' fall; the being's whole() squares the lacks. Lowering a lack .9 -> .8 and
   .2 -> .1 count the same to EM1 and not to the being. EM1's hand test stays valid; it is not "chosen by the same judge as the
   being". First line to unify in the next structure (EM1's results kept as they are).
 - device-fitting: exact save and restore for branches; Mind.rest() already does the large learning when resting and books what
   exceeded its cap (rest_lost); EventMemory's list slicing could be a ring (not measured as a bottleneck).
Her decision for me: finish EM1 as registered, read as "the effect of the last experience on the choice between two hands". Next,
two changes apart: first, where EM1's lack-fall and the being's change of wholeness rank candidates differently - unify the judge;
then keep the short sense opened by an act in the event so other gestures can read it. First test at AU1: does one answer heard
and gone change the next hand; then does it check when it does not yet know; then does a past life cut trial and error when the
means of checking changes at a new device. The place skill is kept; which of hand, place or sound is the answer is never decided
outside choice.

## Astra's reply 29 (2026-11-29): her four CPU prototype experiments, criteria written first, 16 paired seeds each (her prototype; synthetic senses; not the being)
(a) one judge: with lacks .90 / .25 the learner taught by the SUM of lack fall chose the hand filling the shallow lack by .16, the
one taught by the change of WHOLENESS the hand filling the deep lack by .12 - 16 of 16; with .60 / .60 they chose alike; deaths 0
for both in 3,000 beats (floor). The ranking does turn; a survival gain is not shown in that world.
(b) checking when one needs to: with a valid cue, looking before the first choice 25%, before the second 0%; with shuffled cues
0% / 0%; both bars per seed met in only 4 of 16 - NOT met: selective checking appeared in some seeds, not as a stable ability.
(c) an uncontrollable past: after one forced failure in a new task, switching hands took 0.09 beats after a controllable life and
8.95 after a yoked (replayed) one, still 0.09 / 7.31 in problems 5-12; but delay, less checking and slower switching all in the
expected direction in both spans in only 1 of 16 - a lasting history effect on switching remains; the functional-emotion bar NOT
met (a habit of the particular hand explains it as well).
(d) replacing the memory link with its recording: when the things change sides AFTER the first event, the recording equals the
live memory (74.3% both) - the original criterion not met; where the first hand's OUTCOME itself differed, the memory holding the
new outcome gave 67.1%, the recording of the old 29.3%; before learning both 51.0% - learning made the last outcome be used.
Her limits: (b) and (c) use +1 / -1 outcomes, not the being's continuous wholeness; no claim about the body, voice or consciousness.
Her decisions for me: (1) if own and shuffled stay alike in EM1, diagnose first, read backwards from the second hand, each step over
the cases that passed the step before: was an event opened for the first press -> settled with the first outcome in time -> read by
choice -> did reading another change the candidates' ranking -> did the final hand follow. (2) Then ONE first change by what the
diagnosis shows: events seldom ready -> event boundary and attribution (a start point only from a sense the body really gets that
foretells the outcome's time better than the gesture start - not wiring a skin place by hand); ready and read -> re-score the same
event and candidates under both judges and see how much the ranking moved in that life; ranking moved but the hand stayed -> the
execution path of choice. (3) Then AU1: does a free short answer, given at the same moment of the same being, split the hand
rightly after the sound is gone - before any asking.

## EM1-D prepared (not yet run): the diagnosis chain Astra set, in a separate tool (tools/em_diag.py)
The running lives import tools/em_life.py and atanor_os/emerge/event_memory.py at every new being, so neither is touched while they
run; em_diag.py is a copy of em_life.py with the organ watched (a subclass writes down each event opened, each settle with its
outcome, each time choice reads it). At the second press of each test problem, read backwards, each step over the cases that passed
the step before: an event opened for the first press (between the previous press and that press, same hand; beats from its start
to the press kept) -> settled before the second press, and the outcome it held -> read by choice with that event as the fast one ->
whether an event from another time of the life would have changed which hand the organ ranks first -> whether the hand pressed
followed the organ's proposal. To run on fresh beings once EM1 is done (a CPU run was tried and stopped at loading - the being's
files load onto the GPU somewhere outside Mind.load; not pursued). The viewer was taken down: with the two EM1 lanes the GPU stood
at 15.4 of 16.3 GB.
EM1, said while running: at 21:11 the two lane processes held 19-20 GB of memory each (14 GB of 62 free), growing at each test of
whole-life copies. The side lane was stopped (being 9602, mid-life; it is rerun from its start, same seed); a garbage collection after
every restore was added to tools/em_life.py and tools/em_diag.py - memory only, nothing the being sees or does changes; the beings
from 9503 and 9602 on run with it, 9501, 9601 and 9502 without. The viewer stays down until EM1 is done.

## Astra's reply 30 (2026-11-29): the diagnosis does not wait for the whole of EM1
8 + 8 stays (it judges how consistent an effect is); but "did the second choice have the chance to read the event holding the first
outcome" is a question of the path and can be answered on one being. So at the next free GPU place, the diagnosis copy runs first:
cases where first outcome -> settled event -> read at the second choice hold, and cases where it breaks; tries with no first outcome
kept in the denominator; one seed's diagnosis only narrows the candidates. The memory fix is checked by a same-seed short branch
(old and new: same gestures, same changes of the insides, same choice right after a restore) and memory is read as the value right
after each restore over repeated restores (rising or level). If it rises, one lane only; if trajectories part, old and new reported apart.
Done now: EM1-D on one fresh being (side life, seed 9701, 6,000 beats, tests at 0 and 6,000) as the third GPU process (viewer down;
two EM1 lanes); memory after each restore logged.

## EM1-D result (one being, side life, seed 9701; tools/results/em1d_side_9701.json) - the chain breaks at READING, not at the event
48 test problems (tests at beat 0 and 6,000, both forms). Read backwards from the second press, each step over the cases before:
| step | cases |
|---|---|
| an event opened for the first press (same hand, after the previous press) | 41 of 48 |
| settled before the second press, holding the first outcome | 35 of 41 (it held the outcome rightly: about +.29 after a recovery, -.008 / -.016 - the drain - after none) |
| choice consulted the organ with THAT event as the fast one | **10 of 35** |
| - of the 25 not read: the organ was never consulted before the second press | 16 |
| - consulted, but the fast slot held a later event (a hand start during the busy beats, settled with no outcome) | 9 |
| an event from another time of the life would have changed the organ's ranking of the hands | 2 of 10 |
| the hand pressed followed the organ's proposal | 8 of 10 |
Narrowing (one seed; no effect claimed): the event boundary and the attribution work - the first outcome is held in time. The breaks
come after: (1) in 16 of 35 the second press came by a path of choice that never asked the organ (the being's own pick did not use the
hand at a due moment, or the press came from a gesture already held); (2) in 9 the one fast slot was overwritten by a hand start that
the device did not take; (3) where it was read, the slow learner's ranking hardly depends on the fast event (2 of 10). So of Astra's
three branches this is "events ready, not read": the first change, if one, is in how choice reaches the organ and in which event is
kept - not the boundary and not (yet) the judge.
Memory with the collection after each restore (102 restores): RAM 1.95 -> 2.19 GB and level over the last 30; GPU reserved 1.71 ->
3.30 GB and level. Stable.
Same-seed check of the memory fix: old and new gave the same life in a 500-beat run but not the same test branches - and two runs of
the NEW tool on the same seed differ from each other too (choices and tests). The lives are not bit-reproducible run to run on the GPU,
with or without the fix, so the fix cannot be shown identical by this check; EM1's beings are reported old (9501, 9601, 9502) and new
(the rest) apart, as Astra asked. Within one process a save and restore did give identical twins (XP1's check); across processes no.

## Astra's reply 31 (2026-11-29): neither (a) nor (b) as written - first an upper-bound check
(a) forcing the organ at every press would change the path the being chooses by itself - held. (b) "keep only events where a large
outcome came" would erase exactly the expected recovery that did NOT come - not adopted as written. Her recount of EM1-D: the 10 of
35 mixes beat 0 and beat 6,000; after learning, 20 ready, 5 read, 2 of 5 with a different ranking; at beat 0 the life's store was
empty so the comparison ranking equals its own; and the event used for the ranking read and the one put in the shuffled branch were
drawn separately - so 2 of 5 is sensitivity of ranking to memory content, not a shown behaviour change. Next: at a learned checkpoint,
only where the first event was settled and then pushed out, put it back at the moment the original choice asks the organ - marked
as an UPPER-BOUND diagnosis (the judge picks the event) - and read how the two hands' forecast gap, the ranking, the next hand and
being right change; recovery came / did not, apart; one shared comparison event for the ranking read and the shuffled branch. If
restoring the right memory does not better the choice, no new keeping rule is worth making; if it does, the learning criterion for
keeping an event becomes "did keeping it foretell later outcomes better", which keeps recoveries and empty expectations alike. The
10 never-asked cases are not failures in themselves: count "mistakes that reading would have avoided".

## EM1-U: the upper-bound restore (registered before the run)
tools/em_diag.py, extended: the shuffled branch now gets the same event the ranking was read against. Where, in the lived branch, the
first event was settled and later the slot held another event at a moment choice asked, a third branch from the same saved life:
at every moment choice asks the organ before the second press, if the slot does not hold the first event, the judge puts it back
for that reading only. Read at the first such reading: forecast gap of the two hands restored / as lived, ranking changed or not, the
hand proposed, the next hand pressed, right or not; split by whether recovery came after the first press.
Fresh beings: side 9702, 9703; object 9512, 9513; 6,000 beats; tests at 0 and 6,000 with 24 problems a form. Read at 6,000 only.
Bar for "restoring helps": next press right in the restored branch above the lived branch over the displaced cases (pooled over the
four beings, said as a diagnosis - not an effect estimate); and how many of the lived branch's wrong second presses become right.

## EM1 result - NOT met: neither judgment stands; the being's own last event does no better than one from another time
tools/results/em1/ (16 independent beings), tools/results/em1_read.json. Presses where the arrangement seen was not the one taken: 0.
At beat 6,000, own-relation test form, second press right (mean over beings, 95% interval over beings):
| | OWN last event | SHUFFLED event | own minus shuffled | own, after a first right / wrong |
|---|---|---|---|---|
| object life, thing-test (8) | .45 [.37, .53] | .48 [.41, .57] | -.03 [-.08, +.01] | .53 / .34 |
| side life, side-test (8) | .56 [.50, .64] | .58 [.52, .65] | -.02 [-.08, +.05] | .77 / .32 |
Judgment 1 (own above .5 with the interval clear of it): object no; side touches .50 - not met. Judgment 2 (own above shuffled):
no, in both lives (slightly the other way). The new-tool beings alone (6 + 7) read the same (-.03, -.02); the old-tool beings are
too few to read apart (2 + 1). The side-test pattern "after right .77, after wrong .32" is the same-side habit HL1 showed (repeating a
side is right after a right first choice in that form), not use of the outcome - the shuffled branch shows it equally.
In the life itself, right in the last third: object lives .44-.56, side lives .42-.67.
Read with EM1-D: the event holding the first outcome is ready in time, but reaches choice in about a quarter of the cases after
learning (5 of 20), and where it does the ranking is sensitive to it only sometimes. EM1 as built does not change the being's second
choice by its first outcome. The upper-bound check (EM1-U) is running and decides whether better keeping alone could have mattered.
Three lines: what the developer gave - a two-speed memory at the motor seat, with no answer reaching it. What the being got in its
own life - about 300 presses and 2,000 settled events a life; outcomes held rightly. What it carried to a new condition - nothing
measurable (own = shuffled at things never shown).

## Astra's prototype CT (2026-11-29; relayed by the founder; her CPU prototype, not the being; her files were not opened here): a past life used for CHECKING in a new body
Two bodies: one moves its gaze and sees four synthetic image pieces; one sounds four postures through the separate voice organ's mouth and hears its
own wave with its ear. On changing body the gesture indices are shuffled and each gesture is tried once to see what sense it
makes (a short self-calibration). No answer, no useful-act number, no map between the bodies is given. Slow memory: which gesture
in which scene, with which sense, was followed by better wholeness; fast memory: one cue seen or heard and gone, held to the next act.
In the free version every check costs .02 of the store, and it learns from the real change of wholeness; no rule "check when unsure"
and no bonus for checking. Results in the new body (24 paired seeds a direction; the free version on 24 new seeds):
 check-then-choose test, first 12 problems: useful check 92.4% related life / 30.2% unrelated / 31.9% newcomer; wrong final choices
 .92 / 5.00 / 5.38 (related vs newcomer: 4.46 fewer, paired 95% interval 3.79-5.13);
 free choice of five gestures: when the answer is not yet known, first act a useful check 49.6% / 23.4% / 20.9%; when it is known,
 first act straight to the right one 75.5% / 42.2% / 47.6%; failures or unfinished in the first 24 problems 30.4% / 50.5% / 40.5%
 (10.1 points fewer than the newcomer, interval 0.5-18.6); the experienced moved more (2.06 against 1.80 a problem) - it spent its
 acts on checking.
Her limits: the common code of eye and ear was DESIGNED (one relative-difference function over four senses given to both bodies; the
codes agreed 100%), so eye -> ear and ear -> eye are not two independent successes; gesture pieces and the four-sense boundary given;
CPU prototype only. Controls: without the self-calibration in the new body, useful checks fell from 92.4% to 30.9%; with the new
world's causation reversed, 4.9% in the first 12 problems - the past moves choice strongly and, when it is wrong, misleads strongly:
carrying experience is shown, knowing when to doubt it is not.
What she takes to the main line: not the score but the way - in a new body, try one's own gestures briefly and find old experience
through the senses they make. The next bar: with the designed common code removed, does the being grow the correspondence from its
own gestures and their outcomes, and still make fewer mistakes at problems not met.
My note on how it bears on the main line: in her prototype the memory IS the chooser; in the being, EM1 showed the memory holding
the outcome but reaching choice in about a quarter of the cases. The prototype shows what the memory can do once it decides; the
being's open problem is still the path from memory to choice (EM1-U, running, reads the upper bound of that).

## Astra's prototype UD (2026-11-29; relayed by the founder; CPU prototype, not the being): transfer remains with the designed common code removed
Eye: 36-pixel images; ear: 22 acoustic values read from waves the separate voice organ really synthesised; each body groups its own senses from its own
data; gesture numbers reshuffled; no "this sound is that picture", no simultaneous demonstration, no answer for calibration. In the new
body 240 random gestures with what was sensed before and after; then the correspondence of senses (6) and gestures (5) is found that
best explains, all at once, the changes seen from many starting points ("here this gesture takes me there, that one elsewhere");
recovered in every seed tried; old judgments read through it. Newcomers got the same calibration and mapping, with no past to bring.
24 paired seeds each direction (the same seeds both ways - not pooled to 28): at the FIRST problem in the new body, of the 14 that had
not yet seen the answer, a useful check as the first act 8 of 14 with the related past, 2 of 14 as newcomer, in both directions -
before any outcome of that problem. First 24 problems: useful first check 48.6% / 18.9% (eye -> ear), 48.4% / 19.6% (ear -> eye);
wrong or unfinished 26.0% / 45.5%, 23.6% / 42.0%. Per-being paired gains +29.7 points [16.7, 42.0] and +28.8 [16.9, 40.3]; failures
down with intervals clear of nil - both bars written before met. Correspondence shuffled (old learning kept): useful first check
16.7% / 16.0% - the gain is not "a long life of any kind".
Her limits: the common CAUSAL structure is left in the world (the calibration device has exactly corresponding six states and five
acts under different looks and numbers); the numbers of states and acts are given; the matching algorithm is designed - the being
found WHICH items correspond, not the idea of correspondence; the new problems are of a familiar family; the old body lived 1,200
problems. When the new device's causal structure is also changed, the experienced fail more than newcomers (56.3%, 50.2%); cutting
calibration from 240 to 18 kept much of the result in this small world. The open problem she names: knowing how far a relation may
be carried - with only PART of the relations shared, bring what holds and hold back what does not, and still fail less than a newcomer.
What she takes to the main line: not the complete map of a small world but the principle - use the changes one's own acts produce,
not the look of the senses, as the key to memory.

## Astra's prototype PD and a native port (2026-11-29; relayed by the founder; her work, separate branch codex/shared-life-fork - not merged here)
Partial transfer (CPU prototype): in the new body one of five calibration links changed and, in two of four situations, which check
is useful. Her first rule (lower a memory's weight when old expectation and new outcome differ) beat newcomers but failed MORE than
plain transfer; the second asks "which old situation best foretold whether my insides improved when I just did this act in this
sense", checked on 24 new paired seeds: failures in the first 24 problems selective / plain / newcomer: eye -> ear 18.2 / 22.4 /
49.7%, ear -> eye 16.8 / 18.4 / 50.3% (vs newcomer intervals clear of nil; ahead of plain transfer only eye -> ear, ear -> eye's
interval includes nil). In the changed situations, useful first check rose over the first and last eight meetings from 27 to 62% and
22 to 63%; weight left on the old mapping .93 / .92 where relations held, .19 / .22 where they changed - the judge alone knew which.
The changed relations stay within the existing three checking acts; inventing a never-met relation is not measured.
Native port (s3_e's senses and gestures, the being's own whole() as value; 96 beats in each body, then joined to choice in the new
one; 384 beats, one seed, the hand device): the organ was called 110 times and changed the proposal 77 times - the wiring reaches
the act; presses right 8 of 21 with the port, 10 of 21 with old judgments zeroed - no gain; not adopted. Her next change: hand the
transfer rule evidence in the events the body itself settles, not the change of wholeness at every beat (with the hand's outcome 8
beats late, other gestures in between take the credit).
My note: EM1's organ already settles such events from the body's own lack changes (EM1-D: the first outcome held rightly and in time
in 35 of 41) - the two pieces fit: her selection rule fed with EM1's settled events.

## EM1-U result - putting the right event back does not better the choice (an upper bound; tools/results/em1u_read.json)
Four fresh beings, test at 6,000, 24 problems a form: 191 problems; the first event settled and then pushed out of the slot in 19
(4-6 a being) - so a better keeping rule could reach at most about one problem in ten.
| the first event put back at the moment choice asks | cases | second press right, as lived / restored | ranking changed | wrong -> right | right -> wrong |
|---|---|---|---|---|---|
| recovery came after the first press | 6 | .33 / .33 | 1 | 0 | 0 |
| recovery did not come (the empty expectation) | 13 | .69 / .54 | 4 | 1 | 3 |
| all | 19 | .58 / .47 | 5 | 1 | 3 |
Read by the rule fixed before: restoring the right memory does not make the choice better (if anything slightly worse) - no new rule
for keeping events is worth making. The event arrives; what it carries to the judgment does not help. This agrees with what Astra
found in her native port the same evening: what is passed on from an event to the next choice is the hand and the sign of the
outcome only - the senses before the act are dropped, and with them anything that could tell a moved thing.
Three lines: what the developer gave - a judge's restore of the right event at the right moment. What the being got in its own life -
the settled events of a 6,000-beat life. What it carried to the new condition - with the right event in hand, no better second press.
