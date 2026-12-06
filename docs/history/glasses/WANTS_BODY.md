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

## Re-registered 2026-12-07 (before any data), after the founder's decision on wanting to know
whole() over three bodily deficits, one reward (1 - mean squared deficit):
- heat: battery and CPU temperature above set points (35.0 C, 55 C), scaled by the distance to the guard;
- **progress level** (founder 2026-12-07): a level in [0, 1] that drains slowly every beat and is refilled by the being's
  own learning progress (the drop of its next-view miss on its probe pieces during the last block); empty = "wanting to
  know" at its strongest. It is a bodily state inside whole(), not a second reward;
- (battery charge is left out while charging - the night happens on the charger.)
Controllable first: the only act is work / rest, and both deficits answer to it within minutes (rest cools, work learns).
Step 1 now: curves on the glasses, charging, the being paused for 40 minutes and restarted after: 10 blocks of 2 min work
(the device's own night learning steps on its kept pieces) / 2 min rest, temperatures every 10 s, miss on 8 probe pieces at
each block's end. Guard: battery >= 41.0 C or CPU >= 70 C ends it at once.
Step 2 (PC simulator fitted to step 1), arms and bars as registered above, plus one bar for the new state:
- **it keeps learning when cool:** P(work | battery in the bottom quarter and progress level below half) >= 0.7.
Seeds 27801, 27802, 27803.

## Step 1 result (2026-12-07, glasses on the charger, room air; heat_curves.jsonl, 262 lines)
- Guard never neared: battery 26.5 -> 27.5 C over 40 minutes (flat); CPU 42 -> peaks 57-59 C in each 2-minute work block.
- One-pole fit to the CPU (rmse 2.5 C): rest level 42 C, steady level under continuous work 56 C, time constant 40 s.
  Continuous work would sit about 1 C over the 55 C set point and 14 C under the 70 C guard.
- Learning: probe miss 0.1350 -> 0.1221 over 10 blocks (66-69 steps each); the drop per block shrinks (0.0019 -> 0.0003).
- Real nights in the device log: `paused_min` 0.0 in every night; the hottest end was battery 31.5 C, CPU 53 C.
  The heat rules have never fired.
Price verdict for step 2 as registered: **not run - its answer is foregone.** At room air on the charger, heat is no
danger: the no-heat control cannot trip the guard (bar 2 cannot be met), the battery barely moves (the battery-quarter
bars have no range), and with no real cost, "always work" is best for every arm. Running it would show only my simulator.
What it does show: DUTY_REST = 1.0 halves the night's learning steps for no thermal reason in this condition.
Open (founder's call, not done): drop the duty rest on the charger (the fuse guard stays); the wants line moves to a body
state with a real cost - worn on the head in the day, where the cost is the wearer (display dismissed / glasses off),
as in the founder's fitness of 2026-12-06.
Three lines: gave = a measurement script / got = nothing (the being only paused) / carried = nothing.
Founder 2026-12-07 night: «쉬기 규칙 떼. 굳이 필요없으면 말고» -> done: DUTY_REST 1.0 -> 0.0 on the device (in place; backup
~/atanor/backups/20261207/glass_life.py) and in the PC copy. too_hot()/cooled() (CPU 62 -> 55 C) and the fuse guard stay.
Being restarted 02:34 from its 02:32 save (beats 19169, nights 9). Morning read: nights' steps per minute and temps_end.

## Memory: fuse now, felt channel only if the being can move it (registered 2026-12-07 night, before any read)
Measured 03:00 (adb dumpsys meminfo, /proc/meminfo): total RAM 1,880 MB; used 1,322 MB, available ~560-720 MB; zram swap
1,536 MB (280 MB used). Ours: the being (python) 230 MB PSS (peak 249 MB), eye app 60 MB, Termux 13 MB, the settings helper
app 37.5 MB (closed now, it is not needed while running). Rokid's own assistant: 67 + 38 MB. Ours ~ 300 MB of 1,880.
Fuse applied in place on the device (backup backups/20261207/glass_life_before_memfuse.py; glasses/patch_mem_fuse.py):
- the last fuse: below 160 MB available it saves at once (at most once a minute), so the phone's killer costs ~1 minute;
- the night pause below 220 MB (resume at 300 MB) - this one is a rule, kept only until the price below is read;
- every minute record carries mem_mb.
Founder 2026-12-07: memory should be a felt bodily lack in whole(), with only the kill fuse outside. Theory first: a lack
teaches only if the being's acts move it (controllable first, as decided). Price, read from the device log with no new
run: over the next nights, mean change of mem_mb in minutes the being worked vs rested (night steps vs no steps), and its
size against the spread of mem_mb from other apps. Bar: work lowers available memory by >= 30 MB more than rest, and that
is >= half the other apps' spread. MET -> an unnamed memory channel joins whole() (same form as heat), night pause removed.
NOT MET -> memory is the world's, not the being's: only the fuse stays, the night pause goes too (it guards nothing the
being does).
