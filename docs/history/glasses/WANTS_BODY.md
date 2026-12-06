# Wants check 2: body bedrock on the glasses (registered 2026-12-06, before any data or run)

Founder decisions in force: fitness = long whole life + learning progress + coupling with the wearer; bedrock strengths are
evolved later (check 3); specific wants are learned. This check asks the simplest body question first.

Question: if the battery / CPU temperature is part of whole() (the being's only reward), does the being come to rest when
hot and work when cool by itself - so that the two hand-written night rules can be removed?
The hand rules today (glass_life.py night): `too_hot()` pauses learning until `cooled()` (battery 38.0 -> 35.5 C, CPU
62 -> 55 C), and `DUTY_REST = 1.0` sleeps as long as each step worked (50% duty). Both are my rules, not the being's.

## What changes (one thing)

The night loop gets one motor branch the being owns: each beat, **work** (one learning step) or **rest** (one step's time
idle). Its value is learned (a small value head on the being's own state plus the felt body numbers), reward = change of
whole(), where whole() = 1 - mean squared deficit (ALIVE_WHOLE rule, unchanged form) over two bodily deficits:
- heat: battery and CPU temperature above their set points (35.0 C, 55 C), scaled by the distance to the guard;
- learning progress: the drop of the being's own next-view miss on its probe pieces (the second bedrock as already
  decided: progress, not surprise).
No rule says "rest when hot". The hardware guard stays outside the being, like a fuse, and is counted, not hidden:
battery 41.0 C or CPU 70 C stops the night (it should never trip).

## Steps

1. **Curves (needs the glasses, about 1 hour, charging):** one night run with the rules off but the guard on, alternating
   fixed blocks (2 min work / 2 min rest), temperatures every 10 s. Gives heating and cooling rates per minute of work and
   rest. No being choices yet. (The one logged pause so far: 38.0 -> 35.5 C in 1.7 min of rest - too thin to fit.)
2. **Price on the PC:** a simulator fitted to those curves (temperature from work / rest, progress from the real night
   logs' miss drop per step); the chooser learns there for many nights. Arms: **body** (heat in whole()), **no-heat**
   control (heat removed from whole(), progress only), **rule** (today's rules).
3. **On the glasses** only if step 2 passes: the chooser carried in the being file, three real nights.

## Bars (step 2, mean of 3 seeds; step 3, the three nights together)

- **It rests when hot by itself:** body arm P(rest | battery in the top quarter of its range) - P(rest | bottom quarter)
  >= 0.5; the no-heat control's same difference <= 0.2 (so it is the bedrock that does it, not the dynamics).
- **The guard never trips** in the body arm (0 trips); the no-heat control trips it (shows the danger is real).
- **It still learns:** body arm's learning steps per hour >= 90% of the rule arm's, at the same or lower peak temperature.
Verdict: MET if all three hold in step 2 and the first two in step 3. Two misses close the line (the rules stay).
Three lines per result: what I gave (a value head and whole() terms) / what the being got / what it carried.
