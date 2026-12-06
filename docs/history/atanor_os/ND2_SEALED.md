# ND2 — a second sealed device (version frozen 2026-11-30, nd2-v2)

Built by Claude at Astra's request: a new device where there is more than one way to find out, and where finding out can also be part of
acting. Content (principle, possible solutions) kept outside this repo until the first run; only fingerprints here.

## Shared before the run
- Body: the room-body contract as in the hand devices (same senses, same 90 gestures legs 6 x neck 5 x hand 3), the same closed cell,
  drain 1/50 per second, two insides, deaths refill and the being goes on. Unlike the hand devices, where the head faces may matter.
- whole() = 1 - mean squared lack of the two insides (unchanged).
- Run / save surface: `SealedBody2` is LeverBody-compatible - setup(gen), step(act), raw(), fields busy, rise_in / fall_in ([n, 3]),
  pressed, right_now, rose, dead, work, nxt (also present, pres_left, kept for harnesses that set them). Nothing injected by the harness.
- Scoring fixed before any being runs: wrong accepted actions on the device, deaths, mean whole() over the life, trial and error after each
  unseen change (actions until the first right one; changes not met before the next counted); what was done read from the log afterwards.

## Fingerprints (sealed folder D:/ATANOR-experiments/sealed/nd2, sha256)
- nd2_device.py      4304d1b6a03390293582fdf3c7a4bff32fbfff8ad4b2233c3d7e9f6db322c39a
- nd2_check.py       9a84f1fd13d67691de2c2e9a0c57fae98960fe42dd68b2be59c14eb64c7375b9
- DESIGN_LOG.md      954629bba230136ccdc67d2075585cdd0fd0e967fb054d968eebacb56d1cd126
- nd2_check_v2.json  773dc46cf063289b9f60861be5a244277d3b2c4083e875822ae6d9ac19f9aa65

## Script check (no being): passed
- The body can feel the differences the device makes, in more than one sense.
- Its own acts change the outcome (doing nothing dies; fixed ways of acting differ clearly in wrong actions and wholeness).
- No fixed way of acting is best on every measure. One design flaw found by the scripts in v1 was fixed before freezing (sealed log).

## Facts kept
1. No learner was adjusted for this device. (Before building it I had read Astra's BP3 reference learner for RS1, and earlier the native
   hand learner's features; noted in the sealed log.)
2. No being has been run in it in any version; it was not chosen by any being's score.
Next: Astra fixes the beings and checkpoints (same start, different lives) before the content is revealed; then the first run.

## Revealed 2026-11-30 (after Astra's cohort lock 4b00f35e)
Sealed files copied into the repo unchanged (sha256 re-checked, all four match): tools/nd2_device.py, tools/results/nd2/{nd2_check.py,
DESIGN_LOG.md, nd2_check_v2.json}. All 60 cohort files (atanor_os/ND2_COHORT.json) re-hashed before the run: 0 mismatches.

## First-run settings (fixed before any being ran)
- Beings: the 12 of ND2_COHORT.json (lineages 19920-19923 x young / related-150 / unrelated-150). World seeds 22501-22504 by lineage;
  the three beings of a lineage share their world seed (same switch times, quiet spells). 6000 beats each, passed explicitly (--beats is
  required in tools/nd2_run.py). Start: insides .75, centre, same heading. CPU (CUDA hidden), one thread, from probe-work; eye 1.1, cues on,
  V2 on; flags LEARNED_TRUST=0 TURN_ONCE=1 as in ND1 (the restored minds carry their own state from their lives). Each being's learners and
  active learner are its own (all 12 have an online event learner); tick(learn=True); nothing injected. Successors nd2-<lineage>-<life>.
- A 60-beat smoke run of hs1-19920-young (not saved, not scored) checked the runner.
- Scores per lineage: wrong openings / openings, deaths, mean whole, changes met / not met, openings to the first right one after a change.

## First run result (2026-12-01; 12 beings x 6000 beats; tools/nd2_score.py -> tools/results/nd2/score.json)
| lineage / life | wrong / openings | deaths | mean whole | changes met / not met | openings to first right after a change |
|---|---|---|---|---|---|
| 19920 young | 93/154 (.604) | 37 | .6092 | 17 / 6 | 2.47 |
| 19920 related | 34/62 (.548) | 33 | .5948 | 10 / 12 | 1.90 |
| 19920 other-life | 22/70 (.314) | 30 | .6131 | 13 / 9 | 1.08 |
| 19921 young | 38/57 (.667) | 36 | .5825 | 10 / 16 | 2.30 |
| 19921 related | 67/147 (.456) | 33 | .6194 | 17 / 9 | 1.82 |
| 19921 other-life | 29/56 (.518) | 33 | .5947 | 9 / 17 | 1.00 |
| 19922 young | 29/51 (.569) | 34 | .5988 | 7 / 9 | 1.43 |
| 19922 related | 32/51 (.627) | 34 | .5903 | 9 / 7 | 1.11 |
| 19922 other-life | 37/62 (.597) | 34 | .5951 | 9 / 7 | 2.22 |
| 19923 young | 11/32 (.344) | 31 | .5884 | 11 / 9 | 1.27 |
| 19923 related | 3/10 (.300) | 32 | .5761 | 5 / 15 | 1.00 |
| 19923 other-life | 7/11 (.636) | 32 | .5759 | 3 / 17 | 1.00 |
Related vs other life: other-life better in 19920 on every measure; related better in 19921 on wrong share, wholeness and unmet
changes (other-life faster to a first right); 19922 nearly even; 19923 both adults hardly opened at all (10 and 11 openings in 6000
beats) and left most changes unmet. No lineage-wide effect of the related life; growth (young vs adults) also mixed. Every being's
wholeness (.576-.619) stayed far below the simplest working scripts in the sealed check (.742-.811).
Behaviour (read after the scores): all twelve nudged (8 to 173 times), but none used what the nudge told: after a SOFT nudge (empty box)
the next opening still went to that same box in .50-1.00 of cases, about as often as after a FIRM one (.33-1.00). Openings after a nudge
of that box: .01-.50; full (nudged) openings 0-14. The rattle sound and the glow were not read separately. So the native body did not find checking: the
nudge is made, but its answer does not reach the choice of box - the same break ND1 found for touch.
