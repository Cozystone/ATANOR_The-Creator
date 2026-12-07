# Mirror monitor: a body on the screen that only the being moves (founder's idea, 2026-12-07 night) - feasibility review

Founder: «어두운 방에서 로키드 안경을 거치해 큰 모니터를 바라보게 두고, 아타노르가 자기 운동 신호로 모니터 속 가상 몸을
직접 움직이게 하면 어떨까? 자기가 움직이는 걸 자기 눈(로키드 카메라)으로 실시간으로 보면서 '내가 한 일과 세계가 한 일의
구별'이나 초기 자기 인식(거울 효과)을 키울 수 있을 것 같아.»

## Why it is a good idea (theory first)
- It opens **self marker 1** (own doing vs the world's) on the real body. Today that marker is "seeds only" (VISION_CHECK):
  on the glasses the being's acts are only *inferred from the head* (blocker 4 of PROJECT_MAP) - it never chooses an act
  whose effect it can see. The screen body gives it its first chosen motor branch with a seen consequence.
- Human precedent, in the order it develops: contingency before mirrors. Infants of 2-3 months kick more when a mobile is
  tied to their foot (Rovee-Collier), and prefer a live (contingent) video of their own legs to a delayed one from ~3-5
  months (Bahrick & Watson 1985; Rochat & Morgan 1995 - spatial congruence matters too). Mirror mark tests come only at 18-24
  months. So the first thing to grow here is **contingency detection**, not "this is me" - honest scale.
- Fits the body contract: the world declares only signals and motor branches; the screen body is one more motor branch
  (K unnamed acts), seen through the eye the being already has. No label says "self".
- Fits the bedrock: the progress level in whole() (wanting to know, decided 2026-12-07) is refilled by the being's own
  learning progress. A body it can move is the most learnable thing in a dark room, so a being that chooses acts by whole()
  should come to act more when the screen answers it - without a rule saying so.

## Feasibility on this PC and these glasses
| part | have | needed |
|---|---|---|
| eye | 64x40 + fovea at ~3.5 frames/s, ~290 ms apart | enough: infants find contingency up to ~1-2 s delays |
| link glasses -> PC | Wi-Fi, ssh/adb, `home_host.py` already shares a file mark | a tiny UDP send of the chosen act (8 bytes), ~10-50 ms |
| screen body | none | a plain 2D body on the big monitor (a few jointed limbs; one act = one limb's push), dark background; ~150 lines |
| acts on the glasses | inferred from the head only | a chosen motor branch (K = 6-8 unnamed acts + "none"), chosen each beat by the being's value on whole() |
| dark room | yes | camera exposure must lock (auto-exposure would make the screen "move" by itself); the eye app can fix it |
| stand | founder has one | glasses fixed facing the monitor; the head does not move, so head-inferred acts are all "still" |
Latency budget: act -> UDP -> render -> monitor (~16-30 ms) -> camera frame (≤290 ms) ≈ 0.3-0.4 s. Fine.

## Measures (to register before any run; draft)
Three conditions, blocks of a few minutes, same screen body, same act choice:
1. **live** - the screen body moves by the being's acts;
2. **yoked** - the screen shows the *recorded* movement of an earlier live block (same motion statistics, no contingency);
3. **delayed** - live but 2 s late.
Reads: (a) the being's next-view miss on the body region: live < yoked (it foretells what it does); (b) act rate: higher in
live than yoked, with no rule (contingency drive from the progress level); (c) after learning, a sudden switch live->yoked
gives a surprise spike only for its own acts' expected effects. Bars to be written with numbers before the first run.
Developer gives: a screen body and a motor branch. The being must get: the difference. Carried: a body-model term in its
one file that shows up again when it later moves a real thing.

## Risks (honest)
- The screen body is a hand-made world - fine as scaffolding, like the room - but its contingency must be found by the
  being, never told. No label "this is you".
- With acts chosen by a value on whole(), the chooser itself is the hard part (value -> choice was our longest wall). Start
  with the simplest: random acts first (contingency learnable from random babbling, like infant motor babbling), choice
  later. Reads (a) and (c) need no chooser; read (b) needs one.
- Auto-exposure and screen flicker can fake motion: the yoked control catches it.

## Verdict of the review
Feasible with parts we mostly have: about one evening of building (screen body + UDP act + motor branch on the glasses +
exposure lock) and one night of blocks. Order: register reads (a) and (c) with random babbling first (no chooser), then (b).
It also serves the mouth: the same setup with the mouth instead of the screen body is self marker 1 by sound (own babble
vs a played recording) - the parrot stage's first step.
Needs the founder for: placing the glasses on the stand facing the monitor in a dark room, and saying which monitor.

## Built (2026-12-07 night): the PC side
`glasses/mirror_body.py` - a full-screen black window with a plain body (head, trunk, two arms, two legs; one joint each).
UDP port 8795 takes one byte per act (0 none, 1-8: one joint one way or the other, 12 degrees). Keys L / Y / D switch live,
yoked (replays the logged live poses at the same 100 ms timing) and delayed (2 s). Every tick's pose and acts go to
glasses/mirror_log.jsonl. Smoke-tested on this PC with fake acts (moves, logs). Not yet: the being's random act sender on the
glasses (a few lines in glass_life, like the babble line) and the eye app's exposure lock - both with the founder present.

## Mirror in simulation, before the hardware (registered 2026-12-07 ~11:05, before any run; PC practice)
Question: does the ONE chooser that passed R1 by sound (learning progress + own effect, the founder's bedrock) work unchanged
on a different body and sense - acts that move a body on a screen, seen by an eye? Same chooser code and constants as R1 form 2
(TEMP .02, EPS .05, K 40/20, 16 candidates, BETA 1.0); only the body and the sense differ.
World: the plain body of glasses/mirror_body.py (4 joints, an act turns one joint 12 deg one way; 8 acts + "still"), drawn
into a 40x64 grey picture; the eye's sense of a slot = column means + row means of the picture (104 numbers, standardised).
The being: W (act class, chosen act's one-hot) -> what the eye sees in the next slot; the class choice (still / act) and the
act among 8 by progress + effect, exactly as R1 (effect = imagined difference between W after the act and W after still).
Conditions (3,000 slots, seeds 27971-27973, each in all four):
- live: the body moves by the being's act at once;
- yoked: the body moves through the live run's recorded poses, whatever the being does;
- delayed: the being's act moves the body 2 slots later (infants prefer live to a 2 s delayed self-view: Bahrick & Watson
  1985; Rochat & Morgan 1995);
- none: the body never moves.
  Bar M-sim: late act rate (slots 1,500-3,000) live >= yoked + 0.15 AND live >= delayed + 0.15, in each seed.
  Reported, no bar: imagined effect per condition; none vs yoked.
  Theory expectation (before): live effect high -> acting kept; yoked and delayed effect ~0 (W sees only the act of this slot)
  -> acting like none. NOT MET -> the chooser is sound-specific or the effect needs a longer window; recorded as a miss.
Amendment before the registered run (smoke on seed 3, not counted): with column + row means the live effect was 0.004 (sound
R1: ~0.4) - a 12 deg limb move barely shows in 104 averages. The eye's sense is now the picture in 10x16 cells (160 numbers).
Chooser, constants, conditions, seeds and bars unchanged.
Final form, fixed before the registered run (2026-12-07 ~11:40). Every change below came from smoke runs on seeds 3 / 4 (never
the registered seeds) and is recorded so the verdict can be judged against it:
1. the eye: 10x16 cells (above) **plus a motion path** (what changed in each cell since the last look) - the official
   two-path vision (magno + parvo, founder 2026-11-22);
2. **own effect = information gain** of knowing the act: a second model W0 foretells the same without the act; effect =
   recent mean of (e0 - e) / e0, per act, floored at 0 (Granger-style; zero-centred, so a world that does not answer gives
   ~0). The imagined-difference form gave spurious effect in yoked/delayed (W is never exact) and acting stayed high;
3. **the world: limbs fall back 30% toward rest each slot** - with clamped limbs every joint ended at its limit and 0 of 456
   late acts moved the body (also fixed in glasses/mirror_body.py for the real monitor).
One chooser: the same information-gain effect is used for R1 again (form 3, consistency, new seeds 27981-27983, same bar
+0.15) so sound and sight share one definition. Mirror seeds 27971-27973, bars as registered above (live >= yoked + .15 and
live >= delayed + .15 in each seed). These runs decide; no further change before them.

### Mirror sim result (2026-12-07 ~11:50; glasses/mirror_sim_gain_magno_results.jsonl) - **MET 3/3**
live - yoked = +0.307 / +0.224 / +0.201; live - delayed (2 s) = +0.197 / +0.153 / +0.315 (bar +0.15 each; seed 27972's delayed
gap is at the edge). Information gain of knowing its act: live 0.19 / 0.23 / 0.21, yoked -0.02 / -0.01 / 0.00, delayed 0.00 /
0.00 / -0.01. The being acts more only when the body on the screen follows its acts at once; a 2 s late body is not taken as
answering it (as infants prefer live to delayed self-views). Sim practice; the real monitor run needs the founder's setup.
R1 form 3 (same information-gain effect, seeds 27981-27983): contingent - yoked = +0.585 / +0.463 / +0.617 -> MET. One chooser,
two bodies and senses (sound/ear, screen body/eye), no change between them.
Three lines: developer gave the worlds (tract + founder's vowels; screen body with limbs falling back to rest), the two-path eye,
and the bedrock's form; the being got: acting where its acts answer, in both; carried: nothing to the glasses yet.
