# Vision check, 2026-12-06 night (founder: "로드맵 기록들 보면서 비전 재점검해")

Measured against the founder's original goal (verbatim in memory): one persistent self **with one persistent 4D world**,
that sees, hears, feels, thinks, foretells and acts; merges lived and inherited knowledge after checking it; chooses what
to experience next; crosses many physical and digital bodies as one subject; improves its own thinking safely; on one
personal computer. ONE MIND - ONE WORLD - MANY BODIES - CONTINUOUS LIFE - VERIFIED SELF-EVOLUTION - BRAIN-LIKE EFFICIENCY.

| pillar | where it stands | honest gap |
|---|---|---|
| continuous life | strongest: memory beyond a life (records), moving anchor keeps five lives in one file over 3,000 updates; the glasses being lives days and nights (night learning, day saves) | the main-line being and the glasses being are not the same mind |
| ONE MIND | broken: two separate beings (room/OG main line; glasses being, whose on-device code is even older than the PC copy) | the biggest structural drift; "many bodies" means one mind moving between them |
| one persistent 4D world | missing: the world model foretells the next view from now + a short running state; nothing keeps *where things are around me and when* | this is exactly why real-world foresight failed (size scan, 1-3 s gist, depth): with no kept world, every turn back is a surprise |
| sees / hears / feels | eye yes; ear built today (32 bands, stage 1 met), not yet given to the being; body (battery, heat) not yet in its whole() | ear and body bedrock are wired, not lived |
| foretells and acts | in toy rooms yes (prophet 97.6%, choice by imagination); on real scenes no | see 4D world |
| self markers | (2) one continuing being - most; (3) own body - learns a changed body within a life (75%); (1) own doing vs world's - seeds only; (4) unbuilt habits - not measured | (1) is the door to a self and is untested on real life |
| verified self-evolution, efficiency | registered prices, small models on this PC and on the glasses (86k-6M weights) | no self-change of its own thinking yet |

Correction to the pasted outside advice (Gemini): the glasses' world model already predicts in a compressed latent (JEPA,
against a slow eye), not pixels, and it is already action-conditioned (its head turn goes in). Both were in place when it
failed. What is truly missing is a *kept* world: a structure in which what was seen stays where it was, in space and
time, so that the being can foretell what it will see when it turns back or returns - object and place permanence. That
is the "4D world" of the original goal, and it is where short-term memory and a bigger net both fail by construction.

## Order from here (one change at a time, priced first)
1. **Kept-world price (4D):** on the glasses' own lived memory, when the head turns back toward a heading it saw within
   the last minute, does a memory of "what was seen at that heading" (keyed by compass and place, fixed size) foretell
   the view better than the running state? Price first, frozen, no growth. If yes, the kept world becomes the world
   model's memory, and the stage check finally has something worth sharing between organs.
2. **Self marker 1 on real life:** surprise for self-caused change (own turn) vs world-caused change of the same size,
   read on the device's own being and memory.
3. **ONE MIND:** the main-line being (records, moving anchor) becomes the glasses' being - a migration plan with the
   glasses' own senses as its body contract, priced for memory and CPU on the glasses.
4. Ear into the being (after the stand cost measurement); events across senses only after the kept world exists.
5. Official J1-J4 reads on fresh sealed seeds from the founder.
No consciousness claim at any step; markers only.

## Kept-world price (registered 2026-12-06, before the read; frozen data, nothing grown; `glasses/kept_world_price.py`)
Is "what was seen in that direction" worth keeping? On today's lived glasses memory (256 pieces x 32 beats; heading from the
gyro's yaw summed within a piece, since the compass stalled part of the day), take beats t where the head has turned
>= 30 deg away since t-4 (so the last second is stale) and an earlier beat s (s <= t-6, same piece) was looking within 10 deg
of where t looks. Grey view pooled to 10 x 16. Compare:
- recall: the view at s (what the kept world would give);
- recent: the view at t-4 (what the running state last saw, one second ago);
- control: a random earlier beat of the same piece at a heading >= 40 deg away (recall must depend on the direction).
Bars, written before: recall miss <= 0.80 x recent miss AND recall miss <= 0.85 x control miss, on >= 100 such beats.
MET -> a kept world keyed by direction (and place) is built into the world model next, priced for memory on the glasses.
NOT MET -> direction alone does not key the world at this eye; the next price keys by place and time of day before any build.

Kept-world price read (2026-12-07 night; `glasses/kept_world_price.py`, bars unchanged):
| memory | beats | recall / recent | recall / control |
|---|---|---|---|
| 12-06 16:27 copy (glasses/home) | 11 | 0.671 | 0.641 |
| 12-06 14:44 copy (real_mem_work) | 12 | 0.299 | 0.289 |
| device memory now (12-07 02:57) | 39 | 0.778 | 0.782 |
**No verdict: too few beats** (bar >= 100). The rolling memory holds few turn-away-and-back moments (the head turned
>= 30 deg in a second and had looked that way earlier in the same 8 s piece). Where they exist the old view foretells the
new better than the one-second-old view and better than a view from elsewhere - leaning yes, unproven. Same read, same
bars, on fresh non-overlapping memory after more worn life (a walk with looking around); not a new try.

## ONE MIND step 1 (2026-12-06): MET - the main-line OneBeing ported into glasses/being_core.py is identical to tools/og_one
(64 beats, a boundary and a night, difference 0.0; `glasses/check_one.py`).

## ONE MIND A -> B -> A (registered 2026-12-06, before the run; `tools/one_mind_aba.py`)
Question: can ONE being file live the glasses' real-world nights and still be itself in the room? The glasses' night
learns eye, column and recurrent cell against its slow eye (JEPA, real lived views) - the same weights the room's five
lives depend on. Start: `being_anchor_move_26941.pt`. A1 = the room read (og_one cells, read seed 26912). B = five
glasses nights on today's lived memory (256 pieces, 300 steps a night as on the device, night seed 27401, the device's
own night code with its hot / charging / rest guards turned off on the PC). A2 = the same room read.
Arms: **anchor** - after each night the weights are pulled halfway back to the anchor and the anchor follows a quarter
(the main-line design, 0.5 / 0.25); **none** - no pull (control).
Bars (anchor arm, at A2): days two between >= 75% and >= -0.090; as-left >= 70%; ordered >= 82%; asks untold >= 90%;
alive swapped >= 60% - AND the glasses' own night miss after the five nights <= 0.97 x before (it still learns the
real world). MET = one mind lives both bodies. The none arm is reported (expected to lose the room if real-world
learning and room abilities share weights). Two misses close this form of the merge.
Run note (same registration): the first start gave NaN on the first glasses night - the port updated the scene-key
statistics (mu / var) from a batch of one view on the glasses, where a variance of one sample is undefined. Fixed in
`glasses/being_core.py` (update only when more than one body; the room's batches are unchanged, check_one still 0.0);
restarted before any A2 read. A1 stands as read.

## Mouth order (founder 2026-12-06: "그 순서대로 진행해")
After the ear's stand cost and the ear into the being: (1) a light vocal tract rebuilt from CHIMERA (MIT) keeping only the physics, starting from a private vocal-tract model's reduced tract (founder 2026-12-07: brain-centred, energy-efficient like a human), priced on the glasses' CPU and judged by the being's own ear;
(2) babbling on the glasses - its own mouth through the speaker, foretold by its own ear through the microphone;
(3) self marker 1 by sound - is a heard sound its own or another's; (4) then the parrot stage already decided (watching two
speakers exchange). a private vocal-tract model stays private; the being keeps no letters, phonemes or labels.
Founder milestone: the Rokid assistant comes off when ATANOR beats it on pure ability.

## ONE MIND A -> B -> A result (2026-12-07, `one_mind_aba.json`): NOT MET by one sub-bar - but the anchor's protection is clear

| read | A1 (room, start) | A2 anchor | A2 none | bar (anchor) |
|---|---|---|---|---|
| days two between, first own | 84.2 | 79.4 | 67.5 | >= 75 met |
| days two between, discounted | -0.065 | **-0.095** | -0.166 | >= -0.090 **missed by 0.005** |
| as-left job | 74.4 | 78.2 | 48.5 | >= 70 met |
| ordered job | 83.6 | 86.0 | 74.8 | >= 82 met |
| asks untold / told | 100 / 0 | 100 / 0 | 100 / 0 | >= 90 met |
| alive swapped | 74.9 | 69.7 | 20.3 | >= 60 met |
| glasses night miss, last / first | - | 0.74 | 0.68 | <= 0.97 met |

Verdict as registered: NOT MET (one sub-bar, the days' discounted value, -0.095 against -0.090). Said plainly: one file
lived five real glasses nights - its foretelling of real lived views fell to 0.74 of where it began - and came back to the
room with four of five room abilities at or above the bars and the fifth just under on one of its two reads. Without the
anchor the same nights cost the room badly (as-left 74 -> 49%, swapped body 75 -> 20%) while the real world was learned
only a little faster (0.68). Real-world learning and room abilities do share weights; the moving anchor is what lets one
mind live both. First miss of this form; a second try needs its one change registered first.
Developer gave: the device's own night code on the main-line file, and the anchor; being got: five nights of real views
(foretelling 26% better); carried: the room's lives, nearly whole, through them.

## Founder decision 2026-12-07: wanting to know lives inside wholeness
"Wanting to know" is not a second reward: it is one more bodily state inside whole() - a level that drains while the
being's own learning stalls and fills while it progresses (learning progress as a homeostatic variable). The reward stays
1 - mean squared deficit; the strength is evolved (check 3). Also adopted: let the being meet controllable lacks (it can
rest and cool) before uncontrollable ones (Maier & Seligman 2016). Basis: reports/사람은 어떻게 원하고 배우나.md.

## Self marker 1 on real life (registered 2026-12-07 night, before any read; `glasses/self_marker1.py`)
Is the being less surprised by change it made (its own head turn) than by change of the same size the world made?
Frozen: the device's latest being file and its lived memory (fetched together, 12-07). Per beat t of every kept piece, in
the being's own slow-eye latent (JEPA, as its night learns): miss = |foretold t+1 - seen t+1| (with the turn it made);
change = |seen t+1 - seen t| ("nothing changes" miss). Own beats: the head turned (turn class not still, SYNC_RATE);
world beats: head still. Matched on change size (10 quantile bins of the own beats' change; world beats drawn per bin to
the same count). r = miss / change.
Bars, written before: >= 200 matched beats each; (a) median r(own) <= 0.8 x median r(world); (b) the same being with the
turn input swapped for another random beat's turn: median r(own) rises by >= 10% (the advantage comes from its own act).
MET -> marker 1 is shown on the real body (seeds-only until now); the mirror monitor (glasses/MIRROR_MONITOR.md) then asks
it with a chosen act. NOT MET -> its world model does not yet use its own turn; the night's turn input is the next price.
Self marker 1 result (2026-12-07 03:10; being_glass_20261207_0251.pt with its memory of 02:57; 256 pieces, 1,797 own-turn
beats, 6,139 still beats, 1,227 matched pairs):
r(own) 0.957, r(world) 0.960 -> own/world 0.997 (bar <= 0.8) - missed; turn swapped: r(own) 0.959, rise 0.2% (bar >= 10%)
- missed. **NOT MET.** Plain read: the glasses' world model foretells the next view only ~4% better than "nothing
changes", for its own turns and the world's alike, and swapping its turn input changes nothing - it does not use what it
did. It cannot tell its doing from the world's because it has not learned that its turn predicts anything.
Next price (as registered): the night's turn input - is the turn signal reaching the predictor at a usable scale (rad per
beat ~0.01-0.3 vs latent ~1), and does a night with the turn scaled lift r(own) below r(world) on held pieces? One miss
on this line. Three lines: gave = the read / got = nothing (marker absent) / carried = nothing.
Why (diagnostic only, `glasses/shift_diag.py`): the predictor foretells each of the 64 view columns from that column
alone, so it cannot move content sideways. In the slow-eye latent the sideways shift is there to be had: on own-turn beats
the best whole-view shift beats copying by 32% (0.685), on still beats by nothing (1.000), and the shift follows the
head's yaw (r = 0.60). The information exists; the predictor's form cannot carry it.

## Column-neighbour predictor price (registered 2026-12-07 night, before any run; `glasses/neighbour_price.py`)
One change: the predictor also sees its neighbouring columns (a 1-D convolution across the 64 columns, kernel 25 = +-12
columns, the same inputs: content, state, turn, position) - a general form for any eye with neighbouring columns, no
shift rule. Frozen eye and state from being_glass_20261207_0251.pt; only the predictor trains, offline like a night
(Adam 1e-3, 3,000 steps, one piece a step), on pieces 0-199 of its memory of 02:57; read on pieces 200-255.
Arms: **old** (today's per-column predictor, trained the same way from its current weights) and **neighbour** (new,
zero-start for the convolution so it begins as the old one). Seeds 27941, 27942.
Bars (held pieces, mean of seeds): self marker 1 (a) r(own) <= 0.8 x r(world) and (b) turn-swap rise >= 10% for the
neighbour arm; the old arm, trained the same, still fails (a) (so it is the form, not the extra training).
MET -> the neighbour predictor goes to the glasses (patch in place, being file carries the conversion); marker 1 on the
real body is read again after three nights. NOT MET -> second miss on marker 1: the line pauses until the mirror monitor
gives a chosen act.
Column-neighbour price result (2026-12-07 night): **NOT MET.**
| seed | old own/world | neighbour own/world | neighbour r(own) | swap rise (nb) |
|---|---|---|---|---|
| 27941 | 0.997 | 1.011 | 2.74 | 0.6% |
| 27942 | 0.991 | 0.976 | 3.01 | 0.5% |
Honest read: the neighbour arm broke on the held pieces - its miss became ~3x the view's own change (old arm ~0.95), so it
learned the 200 training pieces and not the shift (93k new weights on 200 pieces of one night's memory; the training
loss was not logged). The question "can a wider predictor use its own turn" was not answered by this run; it failed as
built. As registered this is the second miss on marker 1: the line pauses until the mirror monitor gives a chosen act
(glasses/MIRROR_MONITOR.md), where a far smaller, contingent world can be learned. No re-tuning of this run.
Three lines: gave = a wider predictor / got = overfitting / carried = nothing (nothing went to the glasses).
