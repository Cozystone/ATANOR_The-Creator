# ND1 design log (sealed until the first run)
- v1 (2026-11-30): rise 8 / fall 14 / busy 16. Script check: the outcome always arrived before the next possible press, so the answer
  sound and the touch could not pay - a script waiting for outcomes was best (6.0% wrong). The device would have reduced to the old
  hand device. Changed before freezing (a design flaw found by scripts, not by any being).
- v2: rise = fall = 24 beats after the press (no timing tell), busy 12; three outcome slots so overlapping outcomes all arrive.
  Script check v2 (64 bodies x 3000 beats, seed 9171): rest 960 deaths; always lever 1 52.3% wrong; random 50.5%; wait-for-outcome
  9.3% wrong, 3.0 presses to first right after a change; switch on the answer sound 6.3%, 2.29; touch then press 7.6%, 1.33 (loses
  in mute spells); senses: answer sounds differ 7.2 log units (mute vs right 5.0), touch .75 vs .25, hum ear difference 1.15 sideways
  vs 0.0 facing the lever. No route dominates on every measure; combining routes would beat each alone.
- No being was run in any version. Parameters were set before each check; the only change was the v1 -> v2 fix above.
