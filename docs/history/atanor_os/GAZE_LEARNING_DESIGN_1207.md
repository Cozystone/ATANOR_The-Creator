# Gaze that the being learns (design, 2026-12-07 night; founder: «시선 학습 설계 ... 사람처럼, 규칙 정하지 말고, 사양조건 지켜»)

## What human gaze does (what we want to see, not what we write in)
| property | in people | where it comes from (the account we follow) |
|---|---|---|
| rate | about 3 saccades a second; fixations 200-400 ms | the eye moves when staying stops paying |
| not straight back | a just-left place is looked at less for ~1 s (inhibition of return, Posner) | a place just looked at has little left to teach |
| to motion and onsets | sudden change pulls the eyes | what one's own movement does not explain (efference cancelled) |
| to hands in tasks | eyes lead and follow the hands (Land & Hayhoe; infants follow parents' hands, Yu & Smith 2013) | hands are where the world changes most |
| "just right" | infants look longest at what is neither fully predictable nor random (Kidd, Piantadosi & Aslin 2012, the Goldilocks effect) | looking pays where learning progresses |
| individual | each person's scan pattern differs and is stable | history-dependent precision (our G2/G6 line) |

## The principle (one, no rule tables)
Looking is an act like any other: it is chosen by what it is worth to the being by its own measure - the progress its own
foretelling makes where it looks (learning progress, the bedrock the founder fixed) plus what its own head did not explain there
(the magno miss: the world's doing). Fixation length, not going straight back, going to moving hands - none of these is written; if
the account is right they come out of the measure:
- while it looks at a place its foretelling there gets better, so the progress there falls -> it moves on (fixation length);
- the place it just left has its progress used up -> it is not chosen again soon (inhibition of return);
- the founder's hands keep changing things -> the miss and the progress there stay high (it follows hands);
- a still wall teaches nothing, a flickering screen cannot be learnt -> both low (Goldilocks).

## The organ (sized for the glasses)
- **Fovea foreteller**: from the 64x64 sharp look (or the centre crop of the 64x40 frame when no sharp look) and the head turn ->
  the next look at the same place. Same shape as magno (16 channels 3x3, about 6k numbers, ~30 ms on the glasses), trained at night
  on its kept fovea crops.
- **Per-column record** (64 columns x 2 numbers: a fast and a slow running average of the fovea foreteller's miss there) - the
  progress at a column = slow - fast (falling error). Fixed size; nothing grows with time.
- **Choice each beat**: value(column) = magno miss there + progress there (both in the same units: mean absolute error), floored at
  0; the column is drawn in proportion to the value. No temperature, no threshold, no hysteresis. The two time scales are the only
  free numbers; they are set from its own life (the fast one = one beat, the slow one = its mean fixation time so far), not by me.
- Cost on the glasses: one more 30 ms foreteller only on the fovea patch (smaller: 64x64 vs 40x64 -> about the same), 128 numbers of
  state. If heat or battery bars miss, both run every second beat.

## Reads (bars written before any read; all observation)
Price first on the PC, offline, on its kept pieces (frames + turns, magno and fovea foretellers grown at night on train pieces):
1. fixation length (beats on the same column +- 2) median between 1 and 3 beats at 4 fps (250-750 ms; people 200-400 ms);
2. inhibition of return: chance of coming back to a column within 4 beats of leaving it <= 0.5 x the chance under the
   proportional-to-miss gaze of today (E-magno);
3. Goldilocks: on held-out pieces, gaze share on columns of middling magno miss > share on the lowest and the highest fifths;
4. hands: on pieces with a hand (G0 labels; regions marked by the founder later), gaze share on the hand's columns > today's gaze.
Then live on the glasses (after a day of wear) with the E-magno body bars (temperature, battery, frames a second).

## Order
1. Fovea foreteller price on the kept fovea crops (232 old; new ones come with eye 0.55's surprise looks).
2. Offline gaze simulation on the kept pieces: today's gaze (proportional to miss) vs learning-progress gaze; bars 1-3.
3. Deploy to the glasses (patched in place, backup), the founder's day as the live read; bar 4 needs his hand marks.
4. Ledger: C7/C11/C12 for the glasses leave when bars 1-4 hold.

## What could make it fail (written before)
- Learning progress on a 4 fps, 30 ms budget may be too noisy to move the eye (then it looks like today's proportional gaze).
- The fovea crops are few (232) until eye 0.55's surprise looks add more.
- Hands: the founder's hands may dominate everything (the research's warned failure: the hand becomes "the object").
