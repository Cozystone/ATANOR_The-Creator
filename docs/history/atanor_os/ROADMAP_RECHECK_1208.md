# Roadmap recheck, 2026-12-08 01:00 - debugging and integration before going on

Founder: «어째 진짜 지능의 핵심처럼 보이는 되게 중요한 것들만 미달인 느낌이다 ... 구조적 맹점들 면밀하게 짚고 하나씩 찾아내는
디버깅 과정 및 통합과정 한번 거쳐야 할 듯». Also asked: video learning, the object/video dilemma, his talk with Gemini.

## 1. What the record says (not how it felt)
Met, and by what: the J series (J1, J2, J4), OG-ask-turns, C7, M2b, Eye G0, efficiency. In almost every one the deciding part
was a structure the developer built (the belief layer, Sinkhorn, expected-worth asking, scaffold-fade, the ledger's D-parts),
with the being's own learning filling slots in it.
Not met, and what each needed the being to learn by itself:
| result | what the being had to learn itself |
| J3 official (late answer) | to use information that arrives late |
| D6-dev2/3/4 | to ask when IT does not know (its own uncertainty) |
| care world v0 | that this sound means that thing |
| Eye G1, gaze v1/v2 | to foretell its view under its own head turn; to look where it learns |
| Periphery P1/P1b | a scene code better than a colour grid |
| Growth report card (tonight) | anything at all across 21 nights on the glasses |
The pattern is real: what fails is representation the being must build from its own experience - what a thing is, what a sound
means, what it does not know, what comes next. Decision logic built around given representations passes. So the core of
intelligence in this project is the part that is not yet working, and the successes do not hide that.

## 2. The report card (Gemini's question, now measured)
21 nights on the glasses, 11 saved beings, same pieces: foretelling = "nothing changes" (1.00x) at every night; head-turn
foretelling = "always still"; scene and hand probes slightly worse than the untrained start. Each night lowers its own loss a
little and nothing accumulates. The glasses being has lived, not grown. (Pilot on pieces the later beings learnt from; the fair
read on new pieces comes after the next wear, before the next night.)
One structural cause already found: the night's GRU gets no gradient through time (state rebuilt under no_grad). An independent
review of the device code is running now (glasses/review_1208/FINDINGS.md) - written by an agent that did not see my theories.

## 3. Video learning and the object dilemma
The dilemma ("objects must be segmented before video can teach, video must teach before objects can be segmented") is the one
infants solve with motion, not with a separate object stage: a thing is what moves together against the rest when the head
moves (common fate, motion parallax; Spelke; Wood's chicks need a smooth moving world). For ATANOR: foretell the next view from
the last view plus its own head turn (video learning); what is left unexplained after its own motion is what the world did; what
is left as one coherent patch is a candidate object. So video learning is not optional and not after objects - it is the first
step, and it is exactly what is failing (foretelling = "nothing changes"; Eye G1 found the JEPA ignores the turn). A pixel-level
foreteller (magno, 16 channels) does beat copying (.87, held-out turn used .68), so the failure is in the being's JEPA setup, not
in the data.

## 4. On the founder's talk with Gemini (read in full)
Agreed: no race to trillion-parameter scale; the moat is a being that learns from one lived life, small enough to live with him.
Two corrections, honestly:
- "Brains do not grow neurons, so size does not matter" is half true. A newborn starts with ~86 billion neurons; what develops
  is connection, not count. Capacity is not free to drop. The device budget (glasses 1.88 GB, the laptop, the PC as home) should be
  used up by the being, not kept tiny for its own sake - but the gate is "does it grow", and tonight it does not grow at ANY size.
- "Use an LLM or search as a tool for knowledge" contradicts the founder's own standing rules (no LLM, no translator in the mind).
  If tools come, they come as things the being learns to use with hands and eyes (track H), not as a hidden mind.
On "is there even a chance": nothing so far proves or disproves it. What would disprove it soon is a being that does not grow when
the learning machinery is right. So the first gate is not JARVIS, it is growth.

## 5. The new order (debugging and integration phase, D)
D1. Independent review -> a ranked list of structural faults in the glasses being (running).
D2. Fix them one at a time on the PC with the kept pieces, each priced by the report card (never by its own loss).
    Gate D2: on pieces it never learnt from, the fixed recipe beats "nothing changes" by >= 10% and improves across 5 simulated
    nights (fixed memory, new pieces in between) on at least 2 of 4 report-card measures.
D3. Deploy to the glasses; fair report card after real days and nights (memory diff = pieces new to every being).
    Gate D3 (= K0 "it grows"): 5 real nights, unseen pieces, >= 2 of 4 measures better than night 21 and none worse.
D4. Integration: the scattered beings (J-line in sims, care world, glasses) are separate files with separate recipes. After D3,
    one being file and one night recipe; the J/D6 abilities are re-proven in it, not assumed.
Until D3 passes: no new organs, no new J/L experiments on the glasses line; sim lines only where they test the same learning
machinery. Efficiency work only if it costs nothing (done for now: display, night x2.2).

## 6. Experiments only possible at home (founder offered)
None needed tonight. Tomorrow's wear gives the fair report-card data; desk sessions help D3 later (same desk, repeated objects
= a place where growth should show first).

## 7. Brain capacity - what it means here (founder sent Gemini's summary, 2026-12-08: «중요한 부분이야»)
Checked against what I know of the sources:
- Bartol, Sejnowski et al. 2015 (eLife): ~26 distinguishable synapse sizes, ~4.7 bits a synapse - real. The 2024 follow-up
  (Samavat et al., Neural Computation, information-theoretic storage per synapse) - real as far as I know. The "~1 PB" brain
  figure is the press-release extrapolation, an upper bound on wiring, not on knowledge.
- Landauer 1986 (Cognitive Science): retained long-term memory ~1e9 bits over a life (~2 bits/s) - real; 1e9 bits is ~125 MB
  (the "~1 GB" in the summary rounds up).
- "PNAS 2025, short-term plasticity enlarges capacity" - not verified; not used.
What follows for ATANOR:
1. Storage is not the bottleneck. What a person keeps is ~100 MB of compressed knowledge; the being's fixed memory (~60 MB of
   pieces on the glasses) and weights (<1 MB) are not too small to hold a life's gist. The founder's bounded-memory rule stands.
2. Landauer measured what is RETAINED and recalled, not the machinery that turns experience into it. That machinery (perception,
   prediction, consolidation) is the large, slowly built part of a brain - and it is exactly what tonight's report card says is not
   working: each night lowers its own loss, nothing is kept. ATANOR's missing piece is consolidation into something compact that
   lasts and is used again, i.e. the ~2 bits a second that stay.
3. So the measure to add to the report card: what each night KEEPS - change in held-out skill that survives the next nights (a
   night's gain measured again after 3 and after 10 more nights), not the night's own loss drop. This is the "functional memory"
   number for a being; growth = it is positive and adds up.
