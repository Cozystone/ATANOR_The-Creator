# ND2 design log (sealed until the first run)
- v1 (2026-11-30): nudge free, nudged opening +.30, plain +.15. Script check: "nudge then open" dominated every measure (wrong 0.4%,
  whole .980, no deaths) - always checking would be the answer even when the body already knows. Changed before freezing.
- v2: a nudge occupies the device 6 beats; nudged opening +.20 (plain +.15). Script check v2 (64 bodies x 3000 beats, seed 9271):
  rest 960 deaths; always the west box 47.4% wrong, whole .712; random box 46.6%, .720; open and switch on a missing rise 5.7% wrong,
  whole .811, 2.0 openings to first right after a change; nudge then open 2.1% wrong, whole .742, 1.25; nudge both then open 9.1%,
  .668, 1.41. Senses: rattle vs silence 5.14 log units, touch .75 vs .25, eye picture difference 2.56 (near and facing the box).
  No route is best on every measure: checking every time costs wholeness; acting without checking costs wrong openings. A body that
  acts when it knows and checks when unsure would beat both.
- No being was run in any version. Parameters set before each check; the only change was v1 -> v2 above.
- Builder's note: before building ND2 I had read Astra's BP3 reference learner (tools/bp3_reference.py) for RS1, and the native hand
  learner's features (before ND1); no learner was changed for this device.
