# The 1-3 s layer, price (registered 2026-12-06, before any run)

Why: the size scan found that no size of the eye + world model foretells the next quarter second better than "nothing
changes" (lived ratio S 1.003). A quarter second ahead is nearly a copy of now, so there is nothing to learn there. Its
registered consequence: the next step is structure (a 1-3 s layer) and more data, not size. Watched video is now 20.5 h.
The stage check also waits on this: its organs had nothing worth sharing.

Question: can the same small world model (size S, 86k weights, design-general) foretell the gist of what it will see
1-3 seconds ahead - the mean of its slow-eye view over beats t+4 .. t+12 - better than "it will look like now", given its
own head turns over that window (its own doing, which it knows)?

Grown on watched video (20.5 h, all but the two last videos; 8,000 updates, batch 32 x 24 beats, seeds 27301 and 27302).
Loss: the 1-3 s gist (from the recurrent state at t and the summed turn over t+1..t+12) plus the next view as before (so
the model is the same being organ with one more head). Reads:
1. gist ratio = miss of the foretold gist / miss of "now" (the view at t) as the gist, on the two held-out videos and on
   today's lived glasses pieces (glasses/backups/20261206/mem, 256 pieces);
2. next-view ratio as in the size scan (reference, not a bar);
3. a second baseline, observe only: "the video's own mean view" as the gist.
Bars, written before (mean of the two seeds):
- the gist ratio <= 0.95 on held-out video AND <= 0.97 on lived pieces.
MET: the layer goes into the glasses being's world model (cost priced first) and the stage check gets its re-run at this
layer. NOT MET: one more structure is not tried by tuning; the next price is what the gist misses (by band and by whether
the head turned), before any new design.
  python glasses/slow_layer.py

## Amended before the real run (2026-12-06), after a 20-update smoke test
The smoke test (20 updates, seed 27399) gave a gist ratio of 0.88 at once: "now" (one view) is an unfair baseline for a
mean of nine views - a model that only smooths "now" beats it. And "the video's own mean" included the future window
(0.40 - a leak). Both replaced before any real read:
- baseline = the past gist: the mean of the slow-eye view over beats t-8 .. t (same smoothing, only the past);
- compared only where t >= 8 and t + 12 is inside the window; training windows are 32 beats (lived pieces are 32 too);
- the video-mean baseline is dropped.
Bars unchanged in form: gist ratio (foretold / past gist) <= 0.95 on held-out video AND <= 0.97 on lived pieces, mean of
seeds 27301 and 27302. The smoke seed 27399 is not used again.

## Result (2026-12-06): NOT MET - the foretold 1-3 s gist is worse than the past gist

| seed | held-out gist ratio | lived gist ratio |
|---|---|---|
| 27301 | 1.294 | 1.498 |
| 27302 | 0.989 | 1.089 |
| mean | 1.142 (bar 0.95) | 1.294 (bar 0.97) |

Both bars missed, and the two seeds disagree widely (one near the past gist, one well above), so the head is unstable,
not just weak. Said plainly: with 20.5 h of kitchen video, the small world model does not foretell what it will see 1-3 s
later better than "the last 2 s, averaged"; on the glasses' own life it is worse still. As registered: no tuning; the
next price is what the gist misses (by image band and by whether the head turned), before any new design. The stage
check re-run keeps waiting.

## Next price: what the gist misses (registered 2026-12-06, before the read; frozen slow_S_27301/27302, nothing grown)
Same reads as above, split by (a) where in the view: left / centre / right third of the 64 columns; (b) the head over the
window: still (|summed turn| in the lowest half) vs turning (top 20%). Written before, how the split is read:
- if the foretold gist beats the past gist (ratio < 1) when still but not when turning -> the failure is in using its own
  turn (the act-conditioning), and the next design is there;
- if it loses (>= 1) everywhere, also when still -> the small world model has no 1-3 s foresight on real scenes at all,
  and the next step is the learning target itself (what is worth foretelling), not the head;
- the third split (centre vs sides) is read only as where it fails, no design follows from it alone.

### What the gist misses - result (2026-12-06, `slow_miss_results.json`)
Ratio foretold / past gist (>= 1 = no better than the past gist):

| seed | held all / still / turning | lived all / still / turning |
|---|---|---|
| 27301 | 1.60 / 1.68 / 1.52 | 1.42 / 1.48 / 1.33 |
| 27302 | 0.99 / 1.02 / 1.00 | 1.02 / 1.06 / 0.99 |

No third of the view is better than the others by much (left / centre / right within ~0.05 everywhere). It loses also
when the head is still - in fact most when still, where the past gist is nearly right and the head adds noise. As
registered: the failure is not the use of its own turn; the small world model has no 1-3 s foresight on real scenes, and
the next step is the learning target itself. Reading of why: the head starts from "now" (one view) and must first learn
to be as good as the past 2 s; the evidence says it does not get there, so whatever it might foresee is buried.

## Change target (registered 2026-12-06, before the run): foretell the change from the past gist, not the gist
One change: the gist head starts from the past gist and foretells only the change (goal - past gist), its output layer
at zero, so it starts at ratio 1.0 exactly and every bit of foresight shows as < 1. Same data (20.5 h), size S, 8,000
updates, batch 32 x 32, new seeds 27311 and 27312. Bars as before: ratio <= 0.95 held-out AND <= 0.97 lived (mean of
seeds). NOT MET twice (this and the first) closes the 1-3 s layer on this eye; then foresight waits for a different
signal (sound, the being's own acts in the world), not more structure on this view.

### Change target - result (2026-12-06): NOT MET - the 1-3 s layer is closed on this eye

| seed | held-out | lived |
|---|---|---|
| 27311 | 0.961 | 1.028 |
| 27312 | 0.956 | 1.026 |
| mean | 0.958 (bar 0.95) | 1.027 (bar 0.97) |

(Watched video had grown to 21.9 h by the start; registered as 20.5 h - noted, not material.) Starting from the past gist
made the head stable (seeds now agree) and it does foresee a little on kitchen video (about 4% better than the past 2 s),
but nothing on the glasses' own life (2-3% worse). Second miss: as registered, the 1-3 s layer on this eye is closed;
foresight is sought from other signals (sound, the being's own acts in the world) and from a kept world, not more
structure on this view. Developer gave: a change target; being got: nothing (a price); carried: nothing.
