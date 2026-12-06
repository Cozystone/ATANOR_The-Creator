# Size scan (registered 2026-12-06, before any run)

Question: does the being's world model need to be bigger than 91k weights to learn the real world, and how big before
the gain stops? Decides the size of the eye + world model the glasses carry (on the NPU later), so that JARVIS-like work
is not found too late to need a datacenter.

What is grown: only the eye and world model (eye convs, column summary, recurrent cell, next-view predictor, slow
target eye). No behaviour, no reward, no labels, no pretrained weights. Four sizes, same shape as the being:

| size | eye channels | recurrent units | weights (about) |
|---|---|---|---|
| S | 24 | 128 | 91k (today's being) |
| M | 48 | 256 | 0.35M |
| L | 96 | 512 | 1.3M |
| XL | 160 | 1024 | 4.6M |

Data: watched experience only - EPIC-KITCHENS-100 videos shrunk to the being's eye (64x40, every other frame = 4 a
second, head turn from the video's gyroscope; axes mapped by variance: GoPro x <-> glasses y (yaw), y <-> x, z <-> z).
The first 5 hours available when the scan starts, minus two whole videos kept out. Same steps and batch for every size
(8,000 steps, 32 sequences of 16 beats). Seed 27001.

Reads (all on data never trained on):
1. lived: all upright pieces the glasses kept (glasses/home, 154 pieces) - next-view miss divided by "nothing changes"
   with the same slow eye (lower is better; 1.0 = no better than copying);
2. watched held-out: the two kept-out videos, same ratio;
3. self-motion: from the eye's view at t and t+1, a ridge read-out of the head's yaw turn on the lived pieces (5-fold, R^2);
4. cost: weights, and ms per beat on this PC's CPU with one thread (a stand-in until the NPU is measured).

Bars, written before:
- size matters if L's lived ratio is at least 0.03 below S's;
- the size to carry is the smallest whose lived ratio is within 0.01 of the best;
- if no size beats S by 0.03, the next step is structure (the 1-3 s layer) and more data, not size.
One run per size, no reruns for a better draw.

## Result (2026-12-06): size does not matter - carry S; next is structure and data, not size

5.14 h watched (29 train videos, held out P02_121 / P02_122), 8,000 steps each, seed 27001, one run per size.

| size | weights | lived ratio | watched held-out ratio | self-motion R^2 | CPU ms / beat |
|---|---|---|---|---|---|
| S | 86k | **1.003** | 1.005 | 0.029 | 0.52 |
| M | 336k | 1.010 | **0.991** | 0.037 | 0.71 |
| L | 1.33M | 1.102 | 1.127 | 0.051 | 2.36 |
| XL | 4.87M | 1.142 | 1.130 | 0.086 | 5.08 |

Bars: L is 0.099 *above* S (worse), not 0.03 below - size does not matter. Smallest within 0.01 of the best lived ratio
(S, 1.003): S (M is 0.007 above, also within, but S is smaller). No size beats S by 0.03 -> as registered, the next step
is structure (the 1-3 s layer) and more data, not size.
Said plainly: no size foretells the lived next view better than "nothing changes" (all >= 1.0); only M on held-out
video goes just below (0.991). At 64 x 40, 4 a second, the next quarter-second is mostly a copy of now, and bigger
models overfit 5 h of kitchen video (worse on both reads). Self-motion read-out grows with size (0.03 -> 0.09) but stays
weak. Cost is no obstacle at S or M (under 1 ms a beat on one CPU thread).
Consequence for the stage check re-run (registered: "at the size the size scan chooses"): the chosen size is S, but
its precondition (organs alone beat "nothing changes") is not met at any size on this data, so the re-run waits until
a structure change (the 1-3 s layer) gives the organs something worth sharing. No re-run now.
