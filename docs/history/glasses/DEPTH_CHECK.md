# Distance check (registered 2026-12-06, before any run) - founder: "거리 감지도 등록해서 진행해"

Question: can the being on the glasses come to sense distance by itself - with no depth labels, no pretrained depth net
and no hand-written depth rule - from what its own body does to its one eye: when the head turns, near and far shift the
same; when the body walks, near things slide and grow faster than far ones (motion parallax). Distance would then live
inside its foretelling of the next view, not as a number I compute.

Theory first (one eye, 64 x 40 over ~106 deg = ~1.66 deg a pixel, 4 beats a second): a walk of ~1.4 m/s moves ~0.35 m a
beat. A thing 2 m away at 45 deg shifts ~7 deg = ~4 px; at 10 m ~0.8 px (below a pixel). So at this eye, near (< ~3 m)
should be sensible from parallax and far should not - a finer eye (the 128 x 80 middle eye kept from watched video) would
be needed for far. Turning gives no distance (the same shift everywhere), which is the control.

## Stage 1 - price: is the parallax signal there in what it lived? (frozen data, nothing grown; `depth_price.py`)

Data: today's lived memory from the glasses (256 pieces x 32 beats, copied to glasses/backups/20261206/mem), its own act per
beat (`forward` = the wearer walked, 12.5% of beats) and its head turn (gyro).
Per beat pair, grey 40 x 64: the best whole-view shift (dx -6..6, dy -4..4) is removed (that is what turning does); what is
left is the residual. Also the best zoom about the centre (scale 0.90..1.12) on top of the shift (what walking forward does
to a scene with depth). Compared on beats with a small head turn (|yaw| in the lowest half): `forward` vs `stay`.
Bars, written before:
- (a) the residual after shift on forward beats >= 1.3 x the same on stay beats (something non-rigid happens when walking);
- (b) the zoom takes away a larger share of the residual on forward beats than on stay beats, by >= 0.05 (absolute share);
- (c) observe only: residual by image band (top / middle / bottom third) on forward beats (near ground at the bottom).
If (a) and (b) hold, stage 2 is built; if not, parallax is not in reach at 64 x 40 / 4 a second and the next step is the
finer eye, not this one.

## Stage 2 - the being learns it (only if stage 1 passes; registered in full before its run)

The next-view foretelling gets the body's own step (the step count it already receives) as an input beside the head turn,
grown on lived and watched pieces; read: its miss on forward beats against the same model without the step input, and a
read-out (linear, read only, never trained into the being) of log distance from its state on scenes the founder stands at
known distances (1, 3, 10 m from a wall). Bars to be written at stage 2's registration.

## Stage 1 result (2026-12-06): NOT MET by a hair - both bars just missed, both in the expected direction

7,936 beat pairs; with a small head turn: 175 forward, 3,793 stay.
- (a) residual after the whole-view shift: forward 0.0925 vs stay 0.0713 -> 1.297 x (bar 1.3) - MISS by 0.003.
- (b) share of the residual the zoom takes away: forward 8.4% vs stay 3.6% -> +0.048 (bar 0.05) - MISS by 0.002.
- (c) observe only: on forward beats the residual is largest at the top third (0.102 / 0.096 / 0.079), not at the bottom
  where the near ground is - so part of what walking adds is not parallax (light, sky, things moving).
Reading: walking does add a non-rigid, zoom-like change at this eye, about as much as the theory allows, but not clearly
enough over 175 walking beats to build on; the theory said far would be out of reach at 64 x 40 and near only just.
As registered: no re-run for a better draw; the next step is the finer eye (128 x 80, ~0.8 deg a pixel), first as a
price on watched video (which keeps that eye), then on the glasses. Developer gave: a measurement; being got: nothing;
carried: nothing.

## Stage 1b - price of the finer eye (registered 2026-12-06, before the run; `depth_price_fine.py`)

Watched video keeps both eyes for the same moments: 64 x 40 (every other frame used, 4 a second) and the middle eye
128 x 80 (4 a second), with the camera's gyroscope. Walking is not marked in watched video, so the question is asked of
every beat pair with a small head turn (gyro |turn| in the lowest 40%): how much of what is left after the best whole-view
shift does a zoom about the centre explain (forward / backward motion through a scene with depth)? Same pairs, both eyes;
shifts searched over the same angles (+-6 / +-4 coarse pixels, +-12 / +-8 fine pixels), zoom 0.90..1.12.
4,000 pairs drawn from the first 30 videos (seed 27201).
Bars, written before:
- the finer eye's mean zoom share >= the coarse eye's + 0.03;
- the share of pairs where the zoom explains >= 10% is >= 1.5 x the coarse eye's.
If both hold, the finer eye is carried into the glasses being for stage 2 (its cost priced first: memory and CPU).
If not, distance by parallax waits (the eye is not the limit, the data or the 4-a-second beat is).

## Stage 1b result (2026-12-06): NOT MET - the finer eye does not see more of the zoom on watched video

4,000 pairs (small head turn, first 30 watched videos): mean zoom share 0.0269 (64 x 40) vs 0.0235 (128 x 80) -> -0.003
(bar +0.03); pairs with zoom >= 10%: 5.8% vs 7.1% -> 1.23 x (bar 1.5). Both miss.
Reading: on kitchen video (mostly standing, hands moving) the finer eye adds no forward-motion structure; the eye is not
the limit here - the data has little walking and 4 a second is coarse for it. As registered, being-side distance by
parallax waits. (Display-side distance for the outline overlay is a separate engineering matter: see the app.)
Two stage-1 misses (lived 64 x 40 by a hair, watched 128 x 80): this route is closed until there is walking data with
the finer eye on the glasses (a recorded walk), which would be a new registration.
