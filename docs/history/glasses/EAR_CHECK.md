# Ear check (registered 2026-12-06, before any run) - agreed earlier ("ear test and NPU cost"), founder asked again

The being on the glasses has no ear. Founder line: sound before text; parrot-level sound learning later (social order
decided: the being watches two speakers). An ear must be like a cochlea, not a recognizer: no words, no labels, no
pretrained audio model - only how much energy there is in each of 32 frequency bands, 10 times a second.

## Stage 1 - can the glasses' app hear at all (Rokid's own assistant listens for its wake word)
The eye app opens the microphone (16 kHz mono), every 100 ms a 512-sample window -> power in 32 log-spaced bands
(100 Hz .. 8 kHz) in dB. Nothing is stored except the last 600 band frames in memory (one minute), read from the PC for
this check; no sound is kept.
Test: 20 s quiet, then the founder talks normally for 20 s, then 20 s quiet.
Bars, written before:
- the app gets frames at >= 9 a second throughout (the assistant does not take the microphone away);
- talking raises the 300-3,000 Hz bands' mean by >= 10 dB over the quiet parts;
- the being is still alive after (memory: one more audio buffer only).

## Stage 2 - cost (on the stand, unplugged, after stage 1): current with the ear on vs off, same way as the glance
measurement (two reps each). Bar: <= +15 mA.

## Stage 3 - the being hears (registered separately, after stage 2): the 32 bands go to the being as one more signal in
the body contract (unnamed, like the other channels); what it does with them is its own (surprise, foretelling).

## Stage 1 result (2026-12-06): MET (by a small margin, glasses on the charging stand, founder talking from in front)
- Frames: arrive past Rokid's assistant, about 9-10 a second (45 in the first ~5 s; the minute ring full at 600).
- Talking: the loudest 20 s of the minute is 300-3,000 Hz mean -38.9 dB vs -49.0 dB for the rest -> +10.1 dB (bar 10);
  against the later quiet part alone +13.1 dB. Not worn: the voice came from in front of the stand, so worn (own voice
  close to the microphone) should be louder - the margin here is the conservative case.
- The being stayed alive (same process through the check).
Raw band frames of that minute: glasses/ear_check_raw.txt (band levels only, no sound). Next: stage 2 (cost, on the stand,
unplugged).

## Stage 2 (2026-12-06, worn, unplugged; founder asked to do it now): NOT DECIDED by current - the fuel gauge updates
only every ~40-60 s, so each 1-minute block held 1-2 real readings: ear on - off = +16 +- 33 mA (4 reps; one block also
caught a switch to OUTLINE). Supplementary (not the registered read): the eye app's CPU, 30 s blocks, ear on 44 / 51 vs
off 52 / 58 ticks a second - the ear's work is below the noise of the rest of the app. A stand measurement with
3-minute blocks is still owed before stage 3.
