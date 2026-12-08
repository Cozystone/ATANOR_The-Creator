# Language focus (founder 2026-12-07: "최대한 언어 이해하고 내면화, 추상화 가능할 상태까지 기르는데에 집중하자")

Principles in force: no translator between the person and the being (no ASR / TTS / LLM / SLM, not even for a while); no
letters, phonemes or labels in its thought; sound before text; reward = its own wholeness only; bounded memory; the owner
is a teacher IN its world. Evidence base: `reports/아기처럼 말 배우는 인공 존재.md` (2026-12-07).

What words need before they can stick (from the report): an ear fine enough for the owner's speech; its own mouth heard by
its own ear (a self-sound loop); a self / other split for sound; replies that come within ~2 s of its own sounds;
"things" carved out of the scene (objects, events) for words to attach to; memory that pools a sound with a thing across
days; a reason for sounding (the owner's reply must matter to its wholeness through the world, never by a rule).

## Gates in order (each registered with bars before its run; two misses close a form)
| gate | question | needs |
|---|---|---|
| E0 ear resolution | can the glasses' ear, at all, tell the owner's minimal pairs (lenis / aspirated / tense stops, close vowels) and a statement from a question? (information in the signal, read by nearest neighbour - not the being) | a fine ear: 64 log bands every 10 ms in the eye app |
| E1 ear in the being | the being's foretelling uses the sound (removing it costs), one mind kept (A -> B -> A room bars) | the ear as one more unnamed input to OneBeing |
| E2 sound statistics | without labels, repeated sound chunks group together (the owner's frequent words recur as the being's own codes) | E1, days of the owner's speech |
| M0 mouth priced | a light vocal tract (physics only, from CHIMERA, MIT) runs faster than real time on the glasses' CPU | a private vocal-tract model reduced tract as the start |
| M1 self-sound loop | its own ear foretells its own mouth's sound (babbling) | M0, speaker + microphone |
| S1 self / other | its surprise is lower for its own voice than for the owner's voice of the same loudness (sensory attenuation, learned, not built) | M1 |
| R1 contingency | replies within 2 s change what it sounds next more than the same replies played out of time (the infant ablation) | S1, the owner |
| O1 things | the being's state carves objects / events that stay the same across views and days (no labels) | kept world (vision check) |
| W1 first words | a sound of the owner's recalls the thing it goes with better than chance, across days | E2, O1 |
| W2 words in use | its own sound changes what the owner does, and that changes its wholeness through the world | W1, R1 |
| I1 inner speech | sounds run inside its imagination foretell further than images alone | W2 |

Honest timing (the report's estimate): E0-R1 judged within a year; first meaningful words 1-2 years; conversation with
natural prosody 3-5+ years, with no evidence yet that current methods reach it.

First now: E0 (needs the owner's voice for ~3 minutes), then E1 and M0 in parallel on the PC.

## E0 - ear resolution (registered 2026-12-07, before any recording)
The eye app keeps a second, fine ear: 64 log bands (80 Hz - 8 kHz) every 10 ms (25 ms window), last 60 s in memory only
(no sound kept). The owner, wearing the glasses, says each item 5 times with a pause between:
A stops: 바 / 파 / 빠 ; B stops: 다 / 타 / 따 ; C vowels: 어 / 오 ; D vowels: 이 / 에 ; E tune: "밥 먹었어." / "밥 먹었어?"
Utterances are cut by energy (above the quiet floor + 10 dB for >= 80 ms). Read (by me, not the being): leave-one-out
nearest neighbour between utterances of a family, on the fine ear (time-normalised to 30 frames) and on the coarse
ear the being would get today (32 bands, 10 a second, pooled the same way).
Bars, written before: fine ear >= 80% correct in each family A-E (chance 33 / 50%); reported, no bar: the coarse ear.
MET -> E1 uses the fine ear (its cost priced first). NOT MET in a family -> that contrast is not in this signal; recorded as
a limit of the body (not tuned).

## E0 result (2026-12-07, `glasses/e0_results.json`): A-D MET, E NOT MET - with a flaw in my design to fix before relying on it
95.6 s of the fine ear while the owner read with the on-screen prompter; 49 syllables cut (one quiet 이 missed) and 10
sentence cuts (two merged question cuts over 1 s left out, so 5 statements vs 3 questions).
| family | fine ear | coarse ear (what the being gets today) | chance |
|---|---|---|---|
| A 바/파/빠 | 100% | 100% | 33% |
| B 다/타/따 | 100% | 100% | 33% |
| C 어/오 | 100% | 100% | 50% |
| D 이/에 | 100% | 100% | 50% |
| E "밥 먹었어." / "?" | 62.5% | 75% | 50% |
Flaw (mine): each item was said five times in a row, so a nearest neighbour can match by when it was said (posture,
loudness drift) rather than by what was said - the 100% may be inflated, and the coarse ear doing as well hints at it.
E (the tune) misses with only 8 cuts. As registered, E is "not in this signal" for now; but because the blocked order is my
fault, one corrected read is registered before relying on any of it:
**E0b (registered now):** the prompter shows the same 12 items in a shuffled order, each 5 times (60 prompts), the
questions with a clear rising end; same cutting, same reads, same bars (>= 80% per family on the fine ear). If A-D hold
in mixed order they stand; if E misses again it is a limit of this ear (pitch needs its own read, a pitch track, as a
new registration - not tuning).

## E0b result (2026-12-07, shuffled order, `glasses/e0b_results.json`): MET in every family - and the fine ear is needed
60 prompts in a shuffled order; the first 60 cuts lined up one-to-one (all 10 sentence prompts fell on the 10 long cuts).
| family | fine ear (64 bands, 10 ms) | coarse ear (32 bands, 10/s, the being's today) | chance |
|---|---|---|---|
| A 바/파/빠 | 86.7% | 80% | 33% |
| B 다/타/따 | 80% (at the bar) | 66.7% | 33% |
| C 어/오 | 100% | 100% | 50% |
| D 이/에 | 100% | 100% | 50% |
| E "밥 먹었어." / "?" | **90%** | **30%** | 50% |
Verdict: E0 MET on the corrected read. The blocked first read had inflated the stops (100% -> 80-87%) and hidden the tune
(62.5% -> 90%). What this says: the glasses' ear carries the owner's Korean stop contrasts, vowels and the question tune -
but only at the fine grain; the coarse ear the being gets today loses the tune entirely (30%) and a third of the stops.
As registered, E1 uses the fine ear (cost priced first: 64 x 100 numbers a second is 25 x the coarse ear).
Three lines - developer gave: a finer ear and a prompter; being got: nothing yet (a read of the signal); carried: nothing.

## Founder notes 2026-12-07
- **OLKAVS** (Korean audio-visual speech, 1,107 speakers, 1,150 h audio / 9 views; AI Hub dataSetSn=538): to be used if
  possible - as WATCHED experience only (raw face video + sound, shrunk to the being's eye and fine ear, raw deleted after
  shrinking, like EPIC). Its transcripts are never given to the being. Needs the founder's AI Hub account and application;
  disk is tight (C: 81 GB, D: 42 GB free), so only a front-view slice. Alternative: ETRI KMSAV (github.com/etri/kmsav).
- **Shared looking made visible (for O1 / W1):** the glasses' eye is on the owner's face, so an object the owner holds up
  and names is large and central by construction. The display can then outline ONLY the thing the being is attending, so
  the owner sees whether they look at the same thing. Rule: the outline must come from the being's own attention / own
  carving of things (fovea, surprise, later O1), never from a segmentation model - until O1 exists it shows "where it
  looks", not "what the thing is".

## E1 price, step 1 (registered 2026-12-07, before measuring): what the fine ear costs the being per beat
The being beats 4 times a second; the fine ear gives 25 frames x 64 bands per beat (1,600 numbers). An ear organ in the
being folds them into the beat: a small temporal conv over the 25 frames (64 -> 32 channels, kernel 5, stride 2) then
mean + max over time -> 64 numbers into the recurrent cell beside the eye's. Measured on one CPU thread of this PC (the
size scan's stand-in) and later on the glasses: ms per beat for the ear organ alone, weights, and its memory per kept
piece (32 beats x 1,600 x 1 byte if kept as uint8 dB = 51 KB a piece, 13 MB for 256 pieces).
Bars: ear organ <= 1.0 ms a beat on one PC thread (the whole S being is ~0.5 ms); memory for the kept pieces <= 16 MB.
**Result:** 0.047 ms a beat on one PC thread, 13,376 weights, 64 numbers into the cell; kept pieces 12.5 MB as uint8 dB -
both bars met. (Glasses CPU still to be measured when deployed; ~10x slower would still be under 0.5 ms.)

## E1a - does hearing help it foretell a speaking mouth? (registered 2026-12-07, before any run; `glasses/e1a_av.py`)
Price on watched OLKAVS front view (shrunk: centre-zoom fovea 64 x 64 at 25/s, fine ear 64 bands at 100/s), design-general
(no being carried yet). A small world model of the size-S kind foretells the next fovea frame (40 ms ahead) in its own
slow-eye latent (JEPA, as the glasses' night does), and the next 4 ear frames. Two arms, same weights budget, same steps:
**av** - the recurrent state takes the fovea and the ear; **v** - the ear input is zeroed (vision alone). Seeds 27601,
27602; held-out speakers (the last two speakers' clips) for the read.
Reads: (1) mouth foretelling ratio = latent miss / "nothing changes" on held-out speech; (2) the same during the owner-like
case of no head motion (all of it here - studio); (3) sound foretelling ratio (ear frames, vs "nothing changes").
Bars, written before (mean of seeds): av mouth ratio <= v mouth ratio - 0.02 (hearing helps foretell the mouth) AND av
mouth ratio < 1.0 (it beats copying at all) AND av sound ratio < 1.0.
MET -> E1b puts the ear organ into the one-mind being (zero-start, so it begins as itself) with the A -> B -> A room bars.
NOT MET -> the coupling is not learnable at this size / data; the next price is data (more TS tars), not tuning.
Data: TS1.tar front view (~30 h expected), shrunk when the download ends; the 10-minute sample only for a smoke test.
E1a amended before any real run (after a 300-update smoke on the 10-minute sample, seed 27699 not reused): the mouth is
foretold 4 fovea frames (160 ms, about a syllable) ahead instead of 40 ms - at 40 ms "nothing changes" is almost exact
and the smoke ratios (2.3 / 2.9) said more about the tight baseline than about seeing. Sound stays one step (40 ms) ahead.
Bars unchanged.

E1a result (2026-12-07; 3.05 h train from 36 clips, 24 held clips, 5 speakers; 6,000 updates each, ~6 min a run):
| arm | seed 27601 mouth / sound | seed 27602 mouth / sound | mean mouth | mean sound |
|---|---|---|---|---|
| av | 1.188 / 0.976 | 1.091 / 0.967 | 1.139 | 0.972 |
| v  | 1.141 / 1.000 | 1.128 / 1.000 | 1.135 | 1.000 |
Bars: hearing helps the mouth (av <= v - 0.02): 1.139 vs 1.115 needed - **missed**; mouth beats copying (< 1.0): **missed**
(both arms worse than "nothing changes" 160 ms ahead); sound beats copying: met (0.972). **E1a NOT MET.**
Honest read: at this size and 3 h of watched speech the model cannot foretell a mouth 160 ms ahead at all, with or without
the ear, so the coupling question was never reached. As registered, the next price is data, not tuning: the TS1 front view
gave 5 h, not the ~30 h expected; one more TS tar (~95 GB download, shrunk then deleted) is the next step. One miss on the
E1a line; a second closes it.
Three lines: gave = a watching world model and 3 h of others' faces and voices / got = a small sound foretelling (3% under
copying), no mouth foretelling / carried = nothing (design-general, no being file).

## M0 - a light mouth (registered 2026-12-07, before any run)
The mouth is a private vocal-tract model's reduced tract, physics only (8 articulators on critically damped springs - drive, tension, voice,
jaw, place, tongue, lip, velum; lungs; a glottal pulse with CHIMERA's shape function, MIT; a ~8-section Kelly-Lochbaum
tube; lip radiation; nasal leak; burst on release), 16 kHz. It lives in the eye app (Kotlin) like the eye: the being sends
8 goals per beat, the app renders and plays. A Python reference (numpy, no numba) stays on the PC (`glasses/mouth_ref.py`);
a private vocal-tract model stays private - the port lives only in glasses/ and the app, which are not exported.
Bars, written before:
1. heard apart by its own ear: 6 postures (open, front-close, back-round, closed-lips, nasal, unvoiced hiss), each rendered
   10 times with jittered goals (+-0.05), read by the glasses' fine ear (64 bands, 10 ms) as 300 ms means; leave-one-out
   nearest neighbour >= 80% (chance 17%);
2. speed: the Kotlin port renders 1 s of sound in <= 100 ms on one glasses core;
3. the Kotlin port matches the Python reference (max |difference| < 1e-3 on a fixed 2 s command sequence).
MET -> M1 (babbling: its own ear foretells its own mouth) is registered next.
M0 result (2026-12-07 night; v0.45 installed on the glasses, 0.44 kept in glasses/relay-android/rollback/):
1. heard apart: 98.3% (bar 80%) - met earlier on the PC;
2. speed on the glasses: 2 s of sound in 67.6 ms on average (34 ms per second, bar 100 ms) - met; the first, cold render
   took 259 ms for 2 s (130 ms per second; the JIT warming once);
3. Kotlin vs Python on the fixed 2 s sequence: max |difference| 0.0 (both float32, same order of operations) - met.
Memory: the eye app with the mouth is 44.8 MB PSS (0.44 was 33.7 MB + 8.3 MB swapped: about the same in all).
**M0 MET.** Three lines: gave = a physical tract (a private vocal-tract model, reduced) / got = nothing yet (it has not moved it) / carried = nothing.

## M1 - babbling: its own ear foretells its own mouth (registered 2026-12-07 night, before any run; `glasses/m1_babble.py`)
Price on the PC with the reference mouth (identical to the glasses' port) and the glasses' fine ear; design-general.
Babbling: 4,000 babbles of 300 ms; each holds a random goal in [0, 1]^8 (all 8 articulators) after the previous one (the
tract moves on from where it was). Each is heard by the fine ear (64 bands, 10 ms frames, 30 frames).
A small forward model (the being's kind: MLP 16 -> 128 -> 128 -> 64 x 30 output, trained only on its own babbles) foretells
what it will hear from (previous goal, new goal). 3,500 babbles train, 500 held out. Seeds 27911, 27912, 27913.
Bars, written before (mean of seeds):
1. it knows its mouth: held-out forward miss <= 0.5 x the miss of "the mean sound" baseline;
2. it can aim its mouth by imagination (a capability probe, not a reward): for each of the 6 M0 postures, heard only as
   sound (300 ms of the rendered posture, 5 jittered renders each), it searches goals whose foretold sound is closest
   (256 random candidates + 100 gradient steps on the forward model), then speaks them; its own ear's nearest-neighbour
   (the M0 reader, built from the 60 M0 renders) names the imitation as the heard posture >= 60% (chance 17%).
MET -> M2 on the glasses (babbling while it lives, the forward model in its one file) and the founder's voice as a target
it may imitate (founder 2026-12-07: «내 목소리 흉내내도 좋겠다. 아님 자기 목소리 찾아도 되고»).
NOT MET -> bar 1 missed: the forward model is too small or babble too thin (price the size); bar 2 only: aiming needs a
better search, not a bigger model.

M1 amended before any run: 1 in 5 babbles repeats its previous goal (a held sound), so the forward model has heard held
sounds - the probe in bar 2 asks it about held postures. The forward model trains 4,000 Adam steps (batch 256, lr 1e-3).
Bars unchanged.
M1 result (2026-12-07 night; 3 seeds, 1.4 min each on the CPU):
| seed | forward miss / mean-sound miss | aim (of 30) | weakest |
|---|---|---|---|
| 27911 | 0.046 | 70.0% | closed-lips 0/5 |
| 27912 | 0.055 | 70.0% | closed-lips 1/5 |
| 27913 | 0.044 | 83.3% | closed-lips 0/5 |
Bar 1 met (0.048 vs 0.5); bar 2 met (74.4% vs 60%, chance 17%). **M1 MET.** Honest limits: the heard targets are the
same tract's own sounds (a parrot hearing itself, not yet a human); closed lips are almost never hit (the forward model
foretells held sounds, and with the lips shut the tract leaks through the nose, so it lands on "nasal").
Three lines: gave = a babble schedule (random goals) and a forward-model shape / got = its own mouth's sound map, learned
only from its own babbling, good enough to aim at heard sounds by imagination / carried = nothing yet (PC, no being file).

## M1b - aiming at a human voice: the founder's (registered 2026-12-07 night, before any run; `glasses/m1b_founder.py`)
Founder: «내 목소리 흉내내도 좋겠다. 아님 자기 목소리 찾아도 되고». Can the M1 way (own forward model, aim by imagination)
reach sounds a human made, which its tract never made?
Targets: 60 steady 300 ms stretches of the founder's recorded sentences (C:/atanor-data/tts/voice_norm, resampled to
16 kHz): in each recording, the voiced stretches with the lowest change of the fine ear from frame to frame and level
within 15 dB of the loudest (vowel-like holds), at most one per recording, at least 30 recordings. No text or labels used.
The being: the M1 forward model trained on its own babble (seed 27931, same recipe), then for each target the same search
(256 random + 100 gradient steps) and it speaks the result.
Distance = the fine ear's 300 ms mean with the band mean removed (timbre, not loudness), Euclidean.
Bars, written before: (1) median distance(imitation, target) <= 0.6 x median distance(random babble, target), with 256
random babbles rendered per target; (2) the imitation is closer than the best of its 256 random candidates (as rendered,
not as foretold) for >= 50% of the targets (imagination beats blind trying).
MET -> the founder's voice is reachable as a target; M2 on the glasses with the founder's live voice as what it may copy.
NOT MET -> its tract or its search cannot reach human vowels yet: price the tract (length / sections, a second formant
reach) before any glasses work. Seed 27931.
M1b result (2026-12-07 night; 60 vowel-like holds from 60 of the founder's recordings; seed 27931):
median timbre distance: imitation 66.4, random babble 141.4 -> ratio **0.47** (bar <= 0.6) - met; the imitation beats the best
of its 256 rendered random tries on **93.3%** of targets (bar >= 50%) - met. **M1b MET.**
Honest limits: "closer than random" is not "sounds like him" - 66 is still about 8 dB a band off on average; held vowels
only (no consonants, no pitch contour, the tract's pitch is not aimed); a single 300 ms mean per target. Not listened to.
Three lines: gave = the founder's recordings as heard sounds (no text) / got = aim toward a human voice through its own
forward model / carried = nothing yet (PC).
E1a second read (registered path "next price is data", 2026-12-07 03:55, before the run): TS1 + TS2 front view, 120 clips
(~10 h, 10 speakers; the last two speakers held out as before), same script, steps, seeds and bars. This is the line's
second and last try: a miss closes E1a. (TS1 results kept in glasses/e1a_results_ts1.jsonl.)
E1a second read result (2026-12-07 ~04:10; 8.13 h train, 96 clips, 24 held clips of 2 other speakers):
| arm | mouth 27601 / 27602 | mean mouth | sound mean |
|---|---|---|---|
| av | 1.260 / 1.267 | 1.264 | 0.821 |
| v  | 1.219 / 1.211 | 1.215 | 1.000 |
Bars: hearing helps the mouth - missed (av worse than v); mouth beats copying - missed (both > 1.0); sound beats copying -
met (0.82, up from 0.97 with more data). **E1a NOT MET, second miss: the line is closed.**
What it says: at this size and 6,000 updates the watching model never learns to foretell a stranger's mouth 160 ms ahead
in its own slow-eye latent - more data made the mouth read worse and the sound read better. The ear learns from others'
speech; the eye does not learn others' mouths this way. Not tuned further (closed). The mouth-sound tie is taken up from
the being's own side instead: its own mouth (M0/M1/M1b met) gives sound it made itself, so the next coupling to read is
own mouth -> own ear on the glasses (M2), and later watching a face with the shared-looking overlay.
Three lines: gave = 8 h of others' faces and voices / got = a better ear (sound 0.82 of copying), no mouth / carried = nothing.

## M2 - babbling in its real body (registered 2026-12-07 night, before any run; app v0.46 + `glasses/patch_babble.py`)
The being lives on the glasses as now; every 15 s while awake it sends one babble (8 random goals, 1 in 5 repeats the last -
the M1 schedule). The eye app speaks it out loud through the glasses' speaker (quiet, gain 0.3) and keeps what its own fine
ear heard (60 frames from the start: 600 ms, room echo and the speaker's latency included) with the goals. Babbling is OFF
unless the founder turns it on (`am start ... --es babble 1`), daytime only, his choice; it can be turned off at any time.
Read on the PC after >= 1,000 babbles (~4 h of babbling): the M1 forward model shape, trained on 85% of the real babbles,
read on the last 15% (by time).
Bars, written before:
1. it knows its real mouth: held-out miss <= 0.5 x the "mean sound" baseline, on the 30 frames where the forward model is
   read best aligned (the lag is chosen on the training part only);
2. it learned its body, not the simulator: on the held real babbles, the real-trained model's miss <= 0.7 x the M1
   simulator-trained model's miss (same goals, same frames).
MET -> the forward model moves into the being's file and its night (M3: own sound vs played-back own sound - self marker 1
by sound). NOT MET bar 1 -> the room and speaker swamp the mouth at this gain (price gain / distance); bar 2 only -> the
simulator already holds what the real loop gives.
Founder actions: install (I do it), then «--es babble 1» when he is fine with quiet babbling sounds near him.

## S1 and R1 in simulation (registered 2026-12-07 ~10:00, before any run; PC practice, kept apart from lived experience)
Why now: M2 (the real body babbling) waits for the founder; the sim uses M1's parts (the a private vocal-tract model-reduced tract, the glasses'
fine ear) and the founder's REAL recorded voice (C:/atanor-data/tts/voice_norm, 149 sentences; steady 300 ms vowel pieces
cut as in M1b). No TTS, no labels, no reward but the being's own learning progress (the second bedrock decided 2026-12-07:
"wanting to know" - the progress level in whole() is refilled by its own prediction getting better).

The being (sim): F1 = M1's forward model (own act -> own heard sound, 30 fine-ear frames), learned from 2,000 random
babbles before the conditions split (same for all), then kept fixed. W = a small world model learned online: (act class,
own heard sound) -> what it hears in the 2 s after (the reply window: 64-band timbre + level; quiet = the noise floor).
Every slot it chooses: quiet, or babble. The class is chosen by its learning progress (IAC style: mean W error of the older
half minus the newer half over that class's last 40 slots; softmax, temperature 0.02, 5% random); a babble's goal among 16
random candidates by the same progress over the 20 nearest past babbles (in F1's predicted-sound space). Nothing in it
names a reply, a caregiver or speech.

The world: a caregiver made of the founder's recorded vowel pieces.
- contingent: after a babble, with p = .8 a reply within the window: the founder piece nearest to the babble's timbre
  (one of the 3 nearest at random - mothers echo and expand); spontaneous talk at p = .1 per slot either way.
- yoked: the SAME reply schedule (slot -> piece) recorded from the contingent run of the same seed, replayed regardless of
  what the being does (same amount, same sounds, no contingency) - the infant ablation (Goldstein, King & West 2003).
- none: no replies, spontaneous talk only.
3,000 slots per run, seeds 27951-27953, each seed in all three conditions.

S1 (self / other by sound; also self marker 1 by sound), on F1 + W after the run, 200 trials each: surprise = error
between what it foretold and what it heard, for (a) its own live babble (act known), (b) a playback of its own earlier
babble at the same level (no act), (c) a founder piece at the same level (no act).
  Bar S1: mean surprise (a) <= 0.5 x (b) and <= 0.5 x (c), every seed. Reported, no bar: (b)/(c) (agency, not sound identity,
  should matter: near 1). Honest scale: in this sim F1 conditions on the act by construction, so S1 here mainly checks that
  the learned forward model is good; the real S1 comes after M2 on the glasses.
R1 (contingency): babble rate (babble slots / slots) over slots 1,500-3,000.
  Bar R1: contingent >= yoked + 0.15, in each of the 3 seeds. Reported, no bar: none vs yoked; vocal matching (distance of a
  babble to the last reply heard, contingent vs yoked); W's reply error late vs early.
  If R1 is NOT MET: the progress-valued chooser does not turn contingency into acting - recorded as a miss of this form;
  second miss closes it.
Developer gives: tract, ear, the founder's recordings, the progress rule's form (bedrock). The being must get: the difference
between the conditions in what it does. Carried: none to the glasses yet (sim practice).

### S1 / R1 sim results (2026-12-07 ~10:25; glasses/r1_sim.py, glasses/r1_results.jsonl)
- **S1 MET** (3/3): own live babble surprise 0.026 / 0.030 / 0.039 vs playback of its own babble 0.98 / 1.00 / 0.93 and a
  founder piece 1.11 / 1.13 / 1.04 (own/playback 0.03-0.04); playback/founder 0.88 in each - agency, not the sound's
  identity, sets the surprise. As registered: largely by construction here; the real S1 comes after M2.
- **R1 NOT MET (first miss of this form):** late babble rate contingent - yoked = +0.251 / -0.279 / +0.055 (bar +0.15 in
  each). Contingent 0.62 / 0.51 / 0.77, yoked 0.37 / 0.79 / 0.71, none 0.49 / 0.47 / 0.55.
  Reading (explain only): the echo mapping is learned early (reply error contingent 0.22 -> 0.20, 0.26 -> 0.21, 0.18 -> 0.23),
  after which learning progress is ~0 in every condition and the near-deterministic chooser (temperature .02) follows noise -
  yoked babbling reached 0.79 in one seed. Theory gap: progress alone does not keep acting tied to a world that answers
  once the answer is learned. Infants keep kicking a contingent mobile long after learning it (Watson 1972; Rovee-Collier):
  the value is in the act's own effect (controllability), which does not decay with learning.
  Next form needs the founder: adding "own effect" (how much my act changes what follows, compared with not acting) to the
  bedrock is a bedrock decision. Without it, a second R1 form under progress alone is not expected to pass (do not spend it).

## Bedrock decision (founder 2026-12-07 ~10:35: "Yes, add it") and R1 form 2 (registered before any run)
Founder added a third bedrock term to whole(): **own effect** - the value of "my act changes the world". Not a rule: nothing
says what to do; an act is worth more when what follows it differs from what would follow doing nothing.
Definition (by the being's own world model, imagined, no label): effect(act) = mean squared difference between W's foretelling
of the reply window after the act and after quiet. Its own sound is the act itself (its body), not counted; only what follows.
Quiet has effect 0 by definition. Value of a class / candidate = learning progress (as in form 1) + 1.0 x effect (same units).
One change from form 1: the effect term. Chooser temperature .02, 5% random, K windows, world, caregiver, slots: unchanged.
New seeds 27961-27963 (each in contingent / yoked / none).
  Bar R1 (form 2): late babble rate (slots 1,500-3,000) contingent >= yoked + 0.15 in each of the 3 seeds.
  Reported, no bar: none vs yoked; effect estimates late (contingent vs yoked); vocal matching.
  NOT MET -> second miss of R1: the line closes until a new idea is priced.
Theory expectation (written before): contingent -> effect of babbling stays high after learning -> babble rate high;
yoked -> W(babble) ~ W(quiet) -> effect ~ 0 -> choice by progress only (as form 1, ~random); gap expected >= 0.3.

### R1 form 2 result (2026-12-07 ~10:36; glasses/r1b_results.jsonl) - **R1 MET (sim)**
Late babble rate contingent - yoked = **+0.706 / +0.215 / +0.565** (bar +0.15 in each of 27961-27963). Contingent 0.98 / 0.97 /
0.97, yoked 0.28 / 0.76 / 0.41, none 0.60 / 0.68 / 0.46. Imagined own effect late: contingent 0.52 / 0.42 / 0.44 vs yoked
0.010 / 0.007 / 0.003 - the being finds by itself that its babble changes what follows only when the world answers it.
S1 MET again on these seeds. Smoke note (before the run): at 300 slots the effect is spurious (too few quiet slots to know
what follows quiet); at 3,000 it is clean.
Three lines: developer gave the tract, the ear, the founder's recorded vowels as a world, and the bedrock's form (progress +
own effect, the founder's decision). The being got: acting more where the world answers its acts, and not where the same
answers come regardless. Carried: nothing to the glasses yet (sim practice); next is the same chooser on a real body.

## E2a - word boundaries from statistics alone (registered 2026-12-07 ~13:20, before any run; PC practice)
Precedent: Saffran, Aslin & Newport 1996 - 8-month-olds find the words of a pauseless syllable stream after 2 minutes, from
transitional probabilities only (within a word 1.0, across words 1/3). No labels, no text, no pauses, no stress.
World: the caregiver (the founder's trained voice, in the world only) says 12 syllables once each: 바 다 키 / 투 고 라 / 피 모 수 / 네 지 로;
each token is cut to its first 260 ms from voice onset (10 ms fades) and reused, so a syllable sounds the same wherever it stands. Four
"words" = those triples. Stream: words in random order, no word twice in a row, no gaps (~6 min, 450 words). Control stream: the same
syllables in random order (no syllable twice in a row), no words.
The being's organ: the glasses' fine ear (64 bands / 10 ms) and a small recurrent foreteller (GRU 96) that learns online, one pass in
order, to foretell the next ear frame; surprise = its miss. Nothing tells it where syllables or words are.
Test (after learning, no updates; a fresh stream of 150 words): surprise at each syllable's onset = mean miss over its first 50 ms.
  Bar E2a: mean onset surprise at word-initial syllables >= 1.25 x at word-internal syllables, in each of seeds 27991-27993; and in the
  control stream (trained and tested the same way, positions counted in threes) the same ratio within 0.85-1.15.
  Reported, no bar: boundary finding by surprise peaks (precision / recall at syllable onsets).
Honest scale: this is the statistical prerequisite of words (infants at 8 months), not word meaning; the foreteller is a practice organ
on the PC, not yet the glasses being's own ear.

### E2a result (2026-12-07 ~13:35; glasses/e2a_results.jsonl) - **E2a MET 3/3**
Word-initial / word-internal onset surprise: **1.344 / 1.261 / 1.260** (bar >= 1.25); control stream .963 / 1.030 / 1.047 (bar .85-1.15).
Boundary finding by surprise peaks (top third of onsets): precision .58 / .61 / .73, control .29 / .38 / .41. Margins are thin in two
seeds (1.26 against 1.25). One unregistered full-length check (seed 6, before the registered run, code unchanged) gave 1.23 / 1.05; its
line was moved out of the results file (scratchpad) and is reported here.
Three lines: developer gave the caregiver's syllables and their order (the world) and the foreteller's form; the being got: more surprise
where one word ends and the next begins, from order alone, in about 6 minutes of listening; carried: nothing into the glasses being yet.
Next on this line: the same foreteller on the founder's own sentences (no labels): do its surprise peaks fall at syllable onsets of
natural speech (judged against energy dips, not text), and do recurring chunks across sentences come to look alike inside it.

## W1-sim - first words across situations (registered 2026-12-07 ~13:55, before any run; PC practice)
Precedent: Smith & Yu 2008 - 12-14-month-olds learn which word goes with which object from scenes that are each ambiguous (two objects
seen, two words heard, no pointing), by tracking co-occurrence across scenes.
World: six objects (plain coloured shapes, drawn 40x64) and six words in the caregiver's voice (공 컵 책 곰 차 빵), two takes of each word
with different synthesis seeds (take a heard while learning, take b only at the test - a word must be known by its sound, not by one
recording). A scene: two different objects side by side (random sides); the caregiver says both their names, order random, no pointing.
The being's organs: the glasses being's OWN eye (being_np from its lived file - grown on the glasses, no pretrained vision): a scene's
look = mean and max of its column features; the fine ear: a word's sound = mean of its voiced frames. One associative map learns online
by the delta rule to foretell the look from the sound (no labels: nothing says which sound is which object).
Test (after 30 scenes, no learning): each word's take b alone -> the look it calls up; the object whose look (alone, centred) is nearest
(correlation) is its answer.
  Bar W1-sim: at least 4 of 6 words right (chance 1 of 6) in each of seeds 28001-28003; control (same scenes, but the caregiver names two
  random words, not the objects present): at most 2 of 6.
Honest scale: a step toward W1 (sound recalls the thing better than chance), in a drawn world with six things; the real W1 needs things
the being carved from its own days (O1) and the founder's live voice.
Amendment before the registered run (from diagnostics on seeds 1-3, never 28001-28003): (1) the test compared a recalled look with a
single centred object, but the being only ever saw two objects side by side and its eye (mean + max of columns) makes those looks
different - so answers collapsed onto one bright object; the test now compares with what scenes holding each object look like
(prototype over partners and sides, the kind of look it learned from). (2) A word's sound as one mean spectrum loses when its consonant
comes; it is now the mean of 4 time parts of the voiced span (256 numbers). (3) The caregiver says a word differently each time: five
takes (a, c, d, e, f; synthesis seeds 27901, 27978-27981), one chosen at random for each naming; take b (seed 27977) is heard only at the
test. Bars, seeds, scenes unchanged.
Second amendment, still before the registered run: (4) the delta rule was unstable at 256 input numbers (rate x input size 5.1 > 2,
learning diverged); it is now the normalised delta rule (step .5 / |s|^2); (5) what a word calls up is compared after removing what any
word calls up (the mean over the six), as the objects' looks are centred. Diagnostic seeds 1-3 after both: 3 / 4 / 4 right, control 0 / 0 / 0.
No further change; the registered run decides.

### W1-sim result (2026-12-07 ~14:30; glasses/w1_results.jsonl) - **W1-sim MET 3/3**
Words right with an unheard take of each word: **4 / 6 / 4 of 6** (chance 1); control (random names) 1 / 1 / 0. Seed 28002 got all six.
Read with care: five changes were made after registration and before this run (test against scene looks, 4 time parts, varied takes,
normalised rule, centred recall) - each from a diagnosed failure on seeds 1-3, none on the registered seeds, all written above.
Three lines: developer gave six drawn things, the caregiver's six words in six takes, the scenes (two things, both named, no pointing), and
the associative rule; the being got (with its own lived eye and its ear): a word heard in a new take calls up the look of the scenes its
thing was in, from co-occurrence alone; carried: nothing into the glasses being yet. What W1 still needs: things the being carved
itself from its days (O1), the founder's live voice, and the map living in the being's one file.

## O1a - the same thing across views, in the being's own lived memory (registered 2026-12-07 ~15:10, before any labelling or run)
Why: real first words need things the being carved from its own days, not drawn shapes (W1-sim's honest limit). Today's school day gave
lived memory where the same kinds of thing recur at other times and angles (laptop and keyboard, handwritten paper, people, ceiling
lights, a lunch tray, a hallway).
Data: the glasses being's memory (256 kept pieces, copied 12:42), the middle frame of every piece. Judge-side labels only (never shown to
the being): I look at each frame and give one of: keyboard-laptop / paper / person-close / people-room / ceiling-floor / hallway-door /
food / dark / other. Labels are written to a file before any feature is computed.
The being's code of a frame: its own eye (being_np from its newest lived file, grown on the glasses by its nights): column features ->
mean and max (48 numbers). Baselines: raw pixels (10x16 RGB, 480 numbers); the same eye with untrained weights (fresh init, seed 0).
Read: leave-one-out nearest neighbour (correlation) among labelled frames of the classes with at least 8 frames, excluding frames of the
same piece and of pieces within 2 of it in memory order? - no: memory slots are not time-ordered; only the same piece is excluded.
  Bar O1a: the being's eye nearest-neighbour accuracy >= raw pixels + 10 points AND >= untrained eye + 10 points AND >= 2 x chance
  (chance = share of the largest class).
  Reported, no bar: per-class recall; the confusion of person-close with people-room.
Honest scale: the being's eye was grown on these very days (its nights learned from this memory), so this asks whether what it grew
groups recurring things - the seed of O1, not O1 itself (O1 needs the same thing kept across days and views in its state).

### O1a result (2026-12-07 ~15:40; glasses/o1a_results.json) - NOT MET (first miss)
Nearest-neighbour "same thing" accuracy over 238 lived frames, 6 classes (chance .433): **being's eye .693**, untrained eye .693,
raw pixels .676. Per class (being / untrained / pixels): paper .82 / .77 / .65; people-room .31 / .19 / .13; person-close .15 / .08 / .23;
keyboard-laptop .84 / .85 / .85; dark 1.0 / 1.0 / .88. The being's eye groups scenes about as well as the same eye with fresh weights:
14 nights of foretelling the next frame have not yet grown "the same thing" beyond what its untrained convolution gives.
Next idea, priced before any form 2 (diagnostic only): temporal slowness - frames seconds apart in one memory piece are mostly the same
things, frames of other pieces mostly not; an eye trained to bring a piece's frames together and push other pieces apart (time-contrastive,
no labels, its own memory) - trained on half the pieces, judged on the other half's frames.
Pricing of temporal slowness (glasses/o1_tcl_price.json; diagnostic, not a gate): trained on the even memory pieces, judged on the odd
pieces' 116 labelled frames (chance .422): lived eye .647, untrained .655, after 200 / 400 / 600 time-contrastive steps .578 / .629 / .681.
+3 points, within the noise of 116 frames - not worth a form 2 at this scale. Reading: the limit is more the eye's resolution and the
amount of lived experience than the rule: the memory keeps 40x64 frames (a face or a cup is a few pixels; "person-close" is grouped by no
eye) and 256 pieces. Next on O1: give the glasses being its official second visual path (the fovea, from the eye app's HD glance) and let
the days add up; price O1 again on fovea crops once the memory keeps them.

## F0 - the second visual path's memory on the glasses (2026-12-07 ~16:10; design step, no gate)
glass_day.py keeps a fovea memory: every ~5 s, if the eye app has a new HD still (eye app 0.54 keeps hd = 2 across restarts, one still
every 5 s), it is cut around the being's own gaze column into a 64x64 crop and kept in a fixed reservoir (256 crops, 3.1 MB:
mem_fovea.u8 + mem_fovea.json with time, gaze, place), off the beat (its own thread). PC test with a fake eye and a fake HD server:
7 crops in 32 s, the crop's colour follows the gaze column. On the glasses: crops are kept, no error, MemAvailable 856 MB unchanged.
First crops: ceiling lights, sharp where the 40x64 eye has a few pixels. Next: let days add up, then O1b on fovea crops (registered
before any read), with the same judge-side labelling and the same three comparisons.

(Correction 2026-12-07 13:22: clock times written as "~HH:MM" in today's afternoon entries were my estimates and run several hours late; the true times are the commit times - e.g. J2-dev registered 13:16, J2-dev met 13:18, the official J2 registered 13:20, before its run.)

### M2 started (2026-12-07 21:03, founder: «옹알이 시작해»)
Eye app 0.55 installed (hd 3: sharp look only on surprise), babbling on (`--es babble 1`, not stored in the app's prefs - it goes off
if the app restarts). Founder 21:0x: «옹알이 중에는 잠들지 않게 해» -> `glasses/patch_babble_awake.py` patched in place on the
device: while ~/atanor/babble_on exists, no night starts and babble lines go on without frames (glasses off the face). First
babbles recorded 21:03 (files/mouth_babble.bin). Read after >= 1,000 babbles as registered above. Noise: steady room sound is fine;
loud talk, music or TV over the 0.6 s after each babble enters its ear as if it were its own mouth (bar 1 would show it).

### M2 read pipeline (2026-12-07 22:05, before any read; `glasses/m2_read.py`)
Amendments written before the read: the lag (30 of the 120 frames) is chosen on the train part by a ridge map (prev, goal) ->
frames, as a cheap stand-in for training the forward model at every lag; bar 2's simulator-trained model gets a per-band level
offset fitted on the train part (the simulator has no room or microphone gain). Babbles counted 22:04: 163 (about 6-7 a minute
with the double sends); the read runs at >= 1,000.

### M2 amendment 2 (2026-12-07 22:28, before any read; founder: «꼭 15초 간격으로 ... 연속적으로 중얼중얼 하는게 더 빠른거 아니야?»)
Babble interval 15 s -> 2 s (device glass_body.py BABBLE_S, patched in place, backup glass_body.py.bak_babble_2s): about 40 babbles a
minute (each 0.3 s sound, then 1.2 s of listening; the app queue holds at most 2). Echo is not a problem at 2 s: each babble's
listening window ends before the next sound starts. The glasses stay on the charger tonight (founder); learning and the read run on
the PC. The read takes the 120-frame babbles from 21:39 on, both rates together, time-ordered as registered.

### M2 result (2026-12-07 22:46; `glasses/m2_results.json`, 1,016 babbles of 120 frames, 21:39-22:44): **NOT MET - bar 1 missed**
Lag chosen on the train part: frames 90-120 (the edge of the range; ridge r2 only .043 at its best). Held-out miss: forward model
93.03 vs the mean sound 93.00 (bar <= 0.5x: missed - it foretells its own sound no better than the room's average); simulator model
2,106 (bar 2 met only because the simulator knows nothing of this room). Registered reading: the room and the speaker swamp the
mouth at this level - the glasses' speakers point at the wearer's ears and the microphone hears its own babble only ~1-5 dB over the
room. The learning is not what failed; the body's loop is too weak. Next (founder's call, as registered): move the mouth to a near
speaker (a phone or the PC beside the glasses) so its own sound reaches its own ear, or keep the glasses' mouth for speaking to the
founder and learn the mouth from a louder loop.

### M2b - the mouth on the PC's speaker (registered 2026-12-07 22:51, before any read; founder: «이 PC 스피커로 옮겨. 모니터에서 소리날거야»)
Eye app 0.59: each babble's goals go to the PC (glasses/pc_mouth.py, the same mouth model, its tract going on from the last sound,
gain 1.0, the monitor's speaker below which the glasses lie); the glasses' own speaker is at 0 and they only listen; records in
files/mouth_babble_pc.bin. First minute (40 babbles): heard +18.3 dB over the rest of the window at 0.28-0.58 s, 88% of babbles
over +3 dB (the glasses' own speaker: about +1 dB). Read with glasses/m2_read.py on >= 1,000 of these babbles, the same bars as M2
(1: held-out miss <= 0.5 x the mean sound; 2: <= 0.7 x the simulator-trained model with a train-fitted level offset).
Honest scale: the mouth is now outside the head (a body part beside it, like a voice heard through the air); the M1 forward model
and the M2 read are unchanged.

### M2b result (2026-12-07 23:17; `glasses/m2b_results.json`, 1,075 babbles spoken by the PC's speaker and heard by the glasses, 22:49-23:16): **MET**
Lag chosen on the train part: 31 frames (0.31 s - the sound's measured arrival 0.28 s; ridge r2 .61). Held-out miss: its forward model
**39.4** vs the mean sound 137.8 (**0.29x**, bar <= 0.5: met); vs the simulator-trained model with a level offset 1,488 (bar 2 met -
but that model knows nothing of this room, so bar 2 is weak). Three lines: developer gave the babble schedule, the mouth model, the
loop (PC speaker -> glasses microphone); being got a forward model of its own real mouth as heard in this room (913 babbles, 4,000
steps); carried: its mouth's sound foretold on 162 babbles it never trained on, at 0.29 of the room's average miss.
Limits: the mouth is a PC speaker beside the glasses (a body part outside the head); one room; the model lives on the PC, not yet in
the being's file; nothing aimed yet (random goals). Next as registered: the forward model into the being's file and its night, and M3
(its own sound vs its own sound played back: self-marker 1 by sound); M1b's aim at the founder's voice with the real loop.

### M2 babbling off (2026-12-07 23:19, founder: «옹알이 소리 더 안나게 해줘»)
App babble off, PC mouth stopped, ~/atanor/babble_on renamed babble_on.off (nights may run again).

## P1 - the parrot's first step: a heard sound copied with its real body (registered 2026-12-08 14:01, before any run; founder «앵무새 단계 기준 등록하고 진행해»)
Where the being stands: M2b MET (its forward model foretells its real mouth - the PC speaker beside the glasses - as its own ear hears
it); nothing heard has been copied in the real body yet (M1b copied the founder's vowels only inside the simulator).
The parrot stage here = (P1) copy a heard sound with its own mouth; (P2) copy another's voice (the founder's) live, in turn, within 2 s;
(P3) sound tied to what is there (a sound used for a thing or to get something - W1/W2 real). P1 first.
**P1-dev (PC, on the real M2b record glasses/backups/20261207_eve/m2/mb_pc_read.bin; no new sound is made):** forward model trained as in
the M2 read on the earliest 85% of the real babbles. Targets = the heard sounds of the held-out 15% (real sounds in the real room, never
trained on). For each target the being picks, by imagination only (its forward model's foretold sound closest to the target's timbre),
one of the acts it really made in the train part; the copy = what its ear really heard when it made that act. Distance = M1b's timbre
distance (mean over the 30 frames, band mean removed). Ceiling checked first (today's rule): oracle = the train babble whose really
heard sound is closest. **Met when** the copy beats the median random train babble on >= 80% of targets AND closes >= half of the gap
between the random median and the oracle (medians over targets), over 3 seeds, verdict on the mean.
**P1 (real, at the desk beside the PC; needs the glasses powered):** the PC speaker plays >= 40 of the founder's recorded holds (a model
speaking in the world - never wired into the being); the glasses hear each; the being aims by its real forward model (free goals, the
M1b search) and its mouth (the PC speaker) answers within 2 s; the glasses hear the answer. Met when the answer's timbre distance to the
heard target is <= 0.6 x the median of 20 random babbles heard in the same session, on the median over targets, AND each answer is
closer to its own target than to a shuffled other target on >= 65% (it copies this sound, not one sound for all). The oracle for the
real read (best of the session's random babbles) is computed and written beside the verdict.
### P1-dev result (2026-12-08 14:01; glasses/p1_dev.py, glasses/p1_dev_results.json; 913 real acts, 162 held-out heard targets, lag 31)
Copy (what its ear really heard for the act its imagination picked) vs target: median timbre distance 20.2 / 20.3 / 20.0 (3 seeds);
random train babble 64.6; oracle 11.4. Beats random on 98.8 / 98.1 / 100% of targets (bar 80%); gap to the oracle closed .835 / .833 /
.839 (bar .5). **Met on its letter - pending the independent re-read (guard).** Limits written now: it chooses among acts it already
made (no new act is spoken); targets are its own mouth's sounds, not another voice; the model lives on the PC, not in the being's file.
P1 tools ready (14:03): glasses/p1_live.py (session at the desk; dry run with a simulated ear goes through end to end - its numbers mean
nothing, the forward model knows the real room, not the simulator); eye app 0.63 gained port 8795 (the fine ear's last 4 s) before
its first install. The real read waits for the glasses, powered, beside the PC speaker as in M2b.
### P1-dev independent re-read (2026-12-08 14:11; glasses/verify_1208/v1-v3, agent given code and data only): HOLDS WITH CAVEATS -> **corrected: not counted as copying a sound's shape**
No leakage (lag on train only; clean time split; numbers reproduced exactly; shuffled goals = chance on 10 seeds; not explained by
time proximity). But about half the babbles are silent (goal 0 switches voicing) and loudness explains 87% of my "timbre" distance:
a picker that matches loudness alone gives the same headline (beats .994, gap .825). Among sounding babbles only: gap .49-.53, beats
.88-.89; with level regressed out: gap .22, beats .77 (bar .5 / .80 - missed). So the being's forward model knows which of its acts
sound and how loud, and only weakly (gap ~.2-.3) what they sound like. Also noted: the same goal spoken twice differs by ~13 - the
oracle (11.4) is at the body's own repeat noise. **Corrected verdict: P1-dev MET only for loud / silent; spectral shape NOT MET.**
**P1 real read amended (before any real run):** targets are sounding holds; only sounding answers and sounding random babbles count;
the distance is on level-free shape (each frame minus its own band mean, then the mean over frames; level regressed out on the
session's random babbles); added control - a level-matched random babble must be beaten on >= 60% of targets. Bars otherwise as
registered. Expectation written now: with shape this weak in its forward model, the real P1 may well miss; if it does, the next step
is the mouth's own learning of shape (more babbles with voicing on, the forward model in the being's nights), not a new measure.
### P1-dev, shape only - ceiling checked first (2026-12-08 15:27; glasses/p1_shape.py)
Before trying to teach the mouth's model more shape, the ceiling of the proxy itself: among 81 sounding targets and 471 sounding past
acts, with loudness regressed out, picking the past act whose GOAL is nearest to the target's own goal (information a copier does not
have) gives beats .80, gap .23; the being's forward model gives beats .77, gap .25 (3 seeds; chance gap -.15). So the model already
picks as well as knowing the target's goal would: what limits shape copying in this proxy is the retrieval itself (471 acts in an
8-dimensional mouth; the same goal spoken twice differs by ~13), not the forward model. The proxy is spent; no model variant was
run. The correction "shape NOT MET" stands for the proxy only. Shape copying can only be read by speaking a new act and hearing
it: the real P1 at the desk.

### P1 real session 1 (2026-12-08 19:12-19:16, at home; glasses beside the PC speaker, eye app 0.69, ear over adb forward): NOT MET
Room -57 dB, a test babble -40 dB. 30 of 40 random babbles heard. 44 of the founder's recorded holds played and heard; **the
being's answer was audible for only 7** (37 answers did not rise 3 dB over the room). On those 7: shape ratio .967 (bar .6), own
closer than shuffled .43 (bar .65), beats a level-matched babble .29 (bar .6), answers 20 dB quieter than their targets. Too few
answers for the read (bar: 40) and no sign of copying in the few. Cause seen in the numbers: the aim asked only for the level-free
shape, and the forward model's nearest "shape" to a voice is mostly a near-silent act - my design choice in the script, not the
being's. One miss.
**Second session registered before running (19:16):** one change - the being aims at the whole sound it heard (its frames as heard:
level and shape together, as an imitator hears loudness too); the read and the bars stay as amended (shape with level regressed
out, >= 40 answered targets, ratio <= .6, own closer than shuffled >= .65, level-matched control >= .6). If missed again the
copying line rests (two misses) and the next step is the mouth's own learning of shape, as written before.

### P1 real session 2 (2026-12-08 19:16-19:19; aim at the whole heard sound): NOT MET - second miss, the copying read rests
32 of 40 random babbles heard; 44 holds heard; 12 answers audible (32 not); on those shape ratio 1.23, own closer than shuffled
.42, beats a level-matched babble .00; answers 20 dB under their targets. The audible answers' goals sit in corners of the mouth's
space (1, 0, .96, 0, 0, .99, 0): the aim left what the forward model ever lived and it is wrong there.
**Why, measured afterwards (ceiling I should have computed before the bar):** the founder's holds arrive at -37 dB; the mouth's
own babbles in the M2b record at -54 median (90th percentile -42.5), half of them not sounding at all. In level-free timbre the
holds lie at 203 (median) from the 552 sounding babbles the being has ever made; the NEAREST of all 552 is still 108 away, while
babbles among themselves are 42 apart (nearest 15) and the founder's holds among themselves 46. **A human voice is nowhere near
anything this mouth has ever produced as this ear hears it** - no choice among its acts, lived or foretold, can copy it; the best
any picker could reach (ratio .53) would be "least far", not a copy. The wall is the mouth as a body (mouth_ref's synthesiser,
its loudness and spectrum through the PC speaker and the room), not the being's learning of it (M2b stands: it knows the mouth it
has). Three lines - developer gave: the mouth, the aim rule; the being got: nothing new; carried: nothing. Next, a body question
for the mouth (a designed part, to be registered before changing): its range must reach voice-like sounds at voice-like loudness
as heard by its own ear - checked first by this very distance (nearest lived babble to a founder hold within the babble-to-babble
spread) - before any copying read is run again. The founder's ruling stands (its own voice or his; no translator).
(Note for the founder's question in the session: the recordings sounded cut because only each one's steadiest 0.6 s - the "hold" -
is played as a target, by design of the read.)

### Mouth v2 - the body question, ceiling first (registered 19:29 2026-12-08, before any babble is collected)
What the mouth lacks, measured on the PC with no room in between (glasses/mouth_range.py; both through the same fine ear): the
founder's holds are low-heavy (band groups low -> high: +17, +24, +14, +1, -7, -13, -15, -21), the mouth's sounds flat to bright
(-6, -2, -2, -1, -4, +1, +5, +9); nearest mouth sound to a hold 105 (median) against the holds' own spread of 56: 1% of holds
within reach. Also seen: a breath that runs out (drive held high goes silent) - half of uniform babbles are silent by that body
rule, not by chance. **One physical lack, one correction:** a voice source falls ~12 dB an octave and the lips give 6 back; this
source had no tilt. With a single pole (-6 dB an octave from 150 Hz, the region of the voice's fundamental) the same mouth
sounds reach the holds: nearest 49, 81% of holds within the voice's own spread (300 Hz: 69%; -12 dB/oct: 12-19%; -18: 0%).
**Mouth v2 = mouth_ref.Mouth + that one pole + a fixed loudness (gain 4: its babbles arrive at the ear about as loud as the
founder's holds - checked: gain 6 gave -33.8 dB against -38.7).** A designed body part (ledger), like a larynx is; nothing
about which sound to make. Its goals and springs are untouched.
**Reads, in order, at the desk (glasses/p1_mouth2.py; PC speaker -> room -> the glasses' fine ear):**
(1) body, as heard: >= 50% of the founder's holds have a heard babble within the holds' own spread (it was 0% with the old mouth:
nearest 108 vs spread 46); (2) know: the forward model of 700 new babbles (goals drawn uniform, as the being babbles), earliest
85% -> latest 15%, miss <= .5 x the mean sound's (M2's bar 1); (3) copy: P1 as amended (>= 40 audible answers, shape ratio <= .6,
own closer than shuffled >= .65, level-matched control >= .6), the aim choosing among goals it has lived. This is a new mouth and
a first read of it, not a third try of the old one. Ceiling noted before the read: the oracle ratio (best lived babble per hold)
is printed beside the being's; if the oracle itself is above .6 the copy bar is out of reach and only (1) and (2) are judged.

### Mouth v2 at the desk (2026-12-08 19:28-19:54; 650 babbles through the PC speaker and the room into the glasses' fine ear; the collection stopped at 650 of 700 when the ear's adb link dropped)
- **(1) Body: MET.** 60 founder holds heard; a heard babble lies within the holds' own spread (49.5) for **68%** of them (nearest
  44.9 median) - with the old mouth 0% (nearest 108 against 46). 80% of the new mouth's babbles sound (old: 51%); they arrive at
  -44 dB (old -54; holds -38).
- **(2) Know: NOT MET by a hair.** Forward model, earliest 85% -> latest 15%: miss 6.04 against the mean sound's 11.91 = .507
  (bar .5). 552 training babbles; M2b had 913.
- **(3) Copy: NOT MET.** 33 of 60 answers audible (bar 40); shape ratio .653 (bar .6; the oracle - best lived babble per hold -
  .43, so the bar is within reach of this mouth); own closer than shuffled .455 (bar .65); beats a level-matched babble .727
  (bar .6: met); answers 7 dB under their targets (old mouth: 20 dB).
Reading: the body change did what it was for - a voice is now inside the mouth's range as its own ear hears it, and the being's
answers moved from "nowhere near" (ratio 1.23, 12 of 44 audible) to "voice-like" (.65, 33 of 60). What is missing is the
particular sound: its answer to one hold is no closer to that hold than to another (.455) - it answers a voice with a voice, not
this vowel with this vowel. That is the forward model's reach (it just misses its own bar), not the body any more. Three lines -
developer gave: the larynx's tilt and loudness (designed part); the being got: a mouth whose babbles cover the founder's voice,
650 lived babbles of it; carried: nothing yet shown. Next (one thing): the being's knowledge of this mouth - more lived babbles
(the nightly babble record going on with mouth v2) until bar (2) is met with margin, then the copy read once more.

### Mouth comparison registered (19:58 2026-12-08, before any number; founder: «CHIMERA 원본이랑 비교 등록하고 진행해. 말은 그래도 할 수는 있어야 유의미하지»)
Three mouths through the same fine ear on the PC, no speaker and no room (glasses/mouth_compare.py): ours as it was (v1), ours
with the larynx tilt (v2), and the CHIMERA original (ext/chimera, MIT; the value-only wrapper mouth.exe, 48 kHz, 17 articulators
+ source: values in, sound out - no text, no phonemes). 1,500 postures each, drawn uniform over each mouth's own ranges, held
0.45 s, the last 0.3 s heard. Against the founder's recordings in two forms: the 74 steady holds, and RUNNING SPEECH - 50 ms
windows across whole recorded sentences (consonants and transitions included; windows within 20 dB of the file's loudest).
Reads: (a) reach - share of holds / of speech windows with a mouth sound within the voice's own spread (median distance among
the founder's own sounds of that kind), and the nearest distance; (b) how many of the mouth's postures sound at all; (c) how
voice-like a typical mouth sound is (mouth -> nearest founder sound); (d) the mouth's own variety (dimensions of its timbre
spread, participation ratio); (e) cost: share of real time on one PC core. **The mouth carried forward is the one with the
highest reach on running speech, if it beats v2 by >= .10 there and is not worse on the holds;** otherwise v2 stays. Limit
stated now: held postures cannot make a stop or a glide - reach on running speech is an upper bound of what steady sounds
cover, not proof of speaking; speaking needs movement between postures, read after the mouth is chosen.

### Mouth comparison result (20:02 2026-12-08; glasses/mouth_compare_results.json; 1,500 postures each, PC, no room)
| mouth | postures that sound | holds within reach (74; spread 56) | running-speech windows within reach (2,698; spread 80) | mouth -> nearest speech | own spread | real-time share |
|---|---|---|---|---|---|---|
| ours v1 | .48 | .07 (nearest 84) | .44 (84) | 57 | 71 | .058 |
| ours v2 (larynx tilt) | .49 | **.65** (52) | **.97** (54) | 39 | 75 | .061 |
| CHIMERA original | **.97** | .61 (55) | .90 (59) | 60 | **99** | .150 |
**By the registered rule v2 stays** (CHIMERA does not beat it by .10 on running speech: .90 against .97, and is level on the
holds). What the table also says: the tilt was the whole gap in steady timbre (v1 .07 / .44); CHIMERA sounds on almost every
posture (ours: half are silent - the breath) and its sounds are more varied (spread 99), at 2.5x the cost. Not measured here, as
stated at registration: movement - stops, glides, the path through an utterance. Variety in dimensions is alike (4.4-4.8).
**Next read registered now (the founder: "it should at least be able to speak"): copy-synthesis ceiling (glasses/mouth_speak.py).**
For three of the founder's recorded sentences, each 50 ms window is given the nearest posture of the mouth's own 1,500 (silence
where he is silent); the mouth then moves through that sequence with its own springs / dynamics and is heard by the same ear.
An oracle (it uses the answer; no being): the best this mouth could do if it knew exactly what to do. Reads: heard path against
the original - median window distance in units of the voice's own speech spread; share of windows where the right order is
closer than the same postures shuffled in time (does it follow the utterance: chance .5); and the sound files, kept local, for
the founder's ear. Both v2 and CHIMERA. No bar: a ceiling, to say what "can speak" can mean for each mouth before anything is
asked of the being.

### Copy-synthesis ceiling (20:05 2026-12-08; glasses/mouth_speak.py; three recordings of ~3 s; an oracle, no being)
Heard path against the original, in units of the voice's own speech spread (1.0 = as far as two random moments of his speech):
ours v2 .66 / .74 / .66; CHIMERA .66 / .70 / .71 (the held postures alone, before any movement: .60-.68 for both). The same
postures shuffled in time: .71-.95. The right order is closer than the shuffled one on 80-87% of windows for both mouths (chance
50%); 12-31 distinct postures used a sentence. **Both mouths, told exactly what to do, follow the path of an utterance in timbre
about equally well, at two thirds of the distance between unrelated moments of speech** - a coarse likeness, not shown to be
intelligible: this ear measures 50 ms timbre, not words, and I cannot listen. The sound files are kept local for the founder's
ear: glasses/backups/20261208_mouthspeak/s_010|s_025|s_060 _founder / _ours_v2 / _chimera .wav. With both reads level, v2 stays
(cheaper, and the being already has 650 lived babbles of it). What neither read settles: whether a listener hears words.
Parrot vocal organ report (agent; 17 sources opened, 8 of them abstracts only): reports/앵무새는 어떻게 사람 말소리를 내나.md - one
source (a pair of membranes; pressure, tension, gap), formants by tongue height / front-back and beak gape, no lips or velum
needed; its inference worth testing later: a self-oscillating source would bring its own spectral tilt.
- 20:07 The founder listened to the copy-synthesis files and judged by ear: **our mouth (v2) sounds more like speech than the CHIMERA
  original.** With the registered rule and both reads this settles the body: v2 is the being's mouth. Next, as written: the being's
  knowledge of it (more lived babbles until the "know" bar is met with margin), then the copy read once more.
- 20:08 Founder's ear, second remark: "not perfect - like speaking with something in the mouth; still better than CHIMERA". Fits what the
  oracle is: held postures chosen every 50 ms from 1,500 random ones (no bursts, no fast closures), and a tilt that takes the
  highs down from 150 Hz. Not acted on yet. Before more babbles: the ear now hears the same sounds ~10 dB lower than during the
  650 (babbles -48.5 against -44, holds -49 against -38) - the glasses or the volume moved; new babbles must not be mixed with
  the 650 under another placement. Pending: one fixed place for glasses and speaker, then the babble record goes on.
- 20:12 Founder: collect now. A fresh record at the present placement (babbles and holds both arrive at about -49 dB), not mixed with the
  650: 700 babbles, mouth v2, gain 4 -> glasses/backups/20261208_m2d/babbles.npz. Then the same three reads (body / know / copy),
  same bars. If the ear link drops the record stands at what was saved.
- 20:14 The fresh record was stopped by the founder (the situation did not allow the sound) after ~100 babbles and discarded at his word
  (glasses/backups/20261208_m2d removed). Nothing read from it. The 650 of 19:28 (m2c) stand. The babble record waits for a time
  and place the founder names.
