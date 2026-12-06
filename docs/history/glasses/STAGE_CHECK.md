# Stage check (global workspace) - registered 2026-12-06, before any run

Question: does a narrow shared stage - one writer at a time, read back by every organ - carry what the organs need as well as
always-on mixing of the same width, and do its "ignitions" (writer switches) come when the world changes rather than when the
head turns? Founder's order: after the glance measurement; runs while the size scan waits for video (it only uses the GPU a few
minutes). Background: Baars / Dehaene global workspace (competition for a limited stage, all-or-none ignition, broadcast),
predictive coding (silent when foretold).

## Being under test (small, design-general - no being is carried)

Five organs, each its own GRU (hidden 64): four eye organs, one per 16 columns of the 64 x 40 view, and one body organ (turns).
Each foretells its own next input: an eye organ its strip pooled to 10 x 4 x 3, the body organ the next turn. Each organ reads a
32-number channel from the others. Three arms differ only in that channel:

- **none**: zeros (organs alone; lower bound)
- **mix**: a learned 32-number summary of all five organs' states, every beat (always-on mixing, same width)
- **stage**: every organ proposes 32 numbers and a score; one writer is chosen (Gumbel, straight-through while growing, the
  highest score when read). Who writes is learned from the organs' own prediction loss only - there is no hand rule such as
  "the most surprised wins"

Data: watched EPIC-KITCHENS frames (4 a second, the two last videos held out) for growing; reads on held-out video and on the
glasses' own lived pieces (glasses/home). 3,000 updates, batch 32 x 16 beats, seeds 27101 and 27102.

## Reads and bars (mean of two seeds)

1. Miss ratio = eye organs' miss / "nothing changes" miss, on held-out video and on lived pieces.
   - The stage **carries**: stage ratio <= none ratio - 0.010 on held-out video.
   - The stage **costs nothing**: stage ratio <= mix ratio + 0.005 on held-out video.
2. Ignition: on held-out video, beats where the head is still (|turn| in the lowest half) and the view changes a lot (pooled
   change in the top 20%) = "world changed"; beats with |turn| in the top 20% = "own turn".
   P(writer switch | world changed) / P(writer switch | own turn) >= 1.5.
   (For mix the same ratio is reported with "switch" = the summary's change in the top 20%; reported, not a bar.)
3. Inner-language openness, **observe only, no bar, no claim**: the stage's contents read as codes (writer x 16 k-means
   clusters); reported: codes in use, unigram vs bigram entropy (are code sequences predictable?), and codes shared between
   watched and lived.

Verdict: CARRIES if 1a holds; WORKS if 1a, 1b and 2 hold. If 1a fails at this size, the stage is priced as "not worth it at this size" (no
local tweaking; one re-run only at the size the size scan chooses).

  python glasses/stage_check.py

## Result (2026-12-06): NOT MET - and the check could not answer its question at this size

| arm | held ratio (27101 / 27102 / mean) | lived ratio (mean) | ignition world/turn |
|---|---|---|---|
| none | 1.035 / 1.029 / 1.032 | 1.588 | - |
| mix | 1.027 / 1.030 / 1.029 | 1.564 | 0.96 / 1.02 (reported) |
| stage | 1.029 / 1.042 / 1.035 | 1.652 | 1.20 / 0.75 -> 0.97 |

1a carries: stage 1.035 vs none 1.032 - MISS. 1b costs nothing: stage 1.035 vs mix 1.029 (+0.006 > 0.005) - MISS.
2 ignition: 0.97 < 1.5 - MISS.
Reading, said plainly: every arm's ratio is above 1 - no organ foretold its strip better than "nothing changes" (the residual
start is exactly 1, so growing made them worse on held-out video and much worse on lived pieces). With nothing worth
sharing, no channel can carry anything; the check was too weak to ask its question. My registration missed a precondition:
the organs alone must first beat "nothing changes". Not a verdict on the stage idea. As registered: one re-run only, at the
size the size scan chooses, on more watched video, and with that precondition written in first.
Observe only (no claim): the stage used 41 codes on video, 36 on lived pieces, 33-34 shared; the next code given the last
needs 2.3-2.4 bits against 4.2 bits alone (partly just the same writer staying on). The body organ never wrote (0%), the
right-most eye strip rarely (5-8%).
