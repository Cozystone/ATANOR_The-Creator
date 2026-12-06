# Vision check, 2026-12-06 night (founder: "로드맵 기록들 보면서 비전 재점검해")

Measured against the founder's original goal (verbatim in memory): one persistent self **with one persistent 4D world**,
that sees, hears, feels, thinks, foretells and acts; merges lived and inherited knowledge after checking it; chooses what
to experience next; crosses many physical and digital bodies as one subject; improves its own thinking safely; on one
personal computer. ONE MIND - ONE WORLD - MANY BODIES - CONTINUOUS LIFE - VERIFIED SELF-EVOLUTION - BRAIN-LIKE EFFICIENCY.

| pillar | where it stands | honest gap |
|---|---|---|
| continuous life | strongest: memory beyond a life (records), moving anchor keeps five lives in one file over 3,000 updates; the glasses being lives days and nights (night learning, day saves) | the main-line being and the glasses being are not the same mind |
| ONE MIND | broken: two separate beings (room/OG main line; glasses being, whose on-device code is even older than the PC copy) | the biggest structural drift; "many bodies" means one mind moving between them |
| one persistent 4D world | missing: the world model foretells the next view from now + a short running state; nothing keeps *where things are around me and when* | this is exactly why real-world foresight failed (size scan, 1-3 s gist, depth): with no kept world, every turn back is a surprise |
| sees / hears / feels | eye yes; ear built today (32 bands, stage 1 met), not yet given to the being; body (battery, heat) not yet in its whole() | ear and body bedrock are wired, not lived |
| foretells and acts | in toy rooms yes (prophet 97.6%, choice by imagination); on real scenes no | see 4D world |
| self markers | (2) one continuing being - most; (3) own body - learns a changed body within a life (75%); (1) own doing vs world's - seeds only; (4) unbuilt habits - not measured | (1) is the door to a self and is untested on real life |
| verified self-evolution, efficiency | registered prices, small models on this PC and on the glasses (86k-6M weights) | no self-change of its own thinking yet |

Correction to the pasted outside advice (Gemini): the glasses' world model already predicts in a compressed latent (JEPA,
against a slow eye), not pixels, and it is already action-conditioned (its head turn goes in). Both were in place when it
failed. What is truly missing is a *kept* world: a structure in which what was seen stays where it was, in space and
time, so that the being can foretell what it will see when it turns back or returns - object and place permanence. That
is the "4D world" of the original goal, and it is where short-term memory and a bigger net both fail by construction.

## Order from here (one change at a time, priced first)
1. **Kept-world price (4D):** on the glasses' own lived memory, when the head turns back toward a heading it saw within
   the last minute, does a memory of "what was seen at that heading" (keyed by compass and place, fixed size) foretell
   the view better than the running state? Price first, frozen, no growth. If yes, the kept world becomes the world
   model's memory, and the stage check finally has something worth sharing between organs.
2. **Self marker 1 on real life:** surprise for self-caused change (own turn) vs world-caused change of the same size,
   read on the device's own being and memory.
3. **ONE MIND:** the main-line being (records, moving anchor) becomes the glasses' being - a migration plan with the
   glasses' own senses as its body contract, priced for memory and CPU on the glasses.
4. Ear into the being (after the stand cost measurement); events across senses only after the kept world exists.
5. Official J1-J4 reads on fresh sealed seeds from the founder.
No consciousness claim at any step; markers only.

## Kept-world price (registered 2026-12-06, before the read; frozen data, nothing grown; `glasses/kept_world_price.py`)
Is "what was seen in that direction" worth keeping? On today's lived glasses memory (256 pieces x 32 beats; heading from the
gyro's yaw summed within a piece, since the compass stalled part of the day), take beats t where the head has turned
>= 30 deg away since t-4 (so the last second is stale) and an earlier beat s (s <= t-6, same piece) was looking within 10 deg
of where t looks. Grey view pooled to 10 x 16. Compare:
- recall: the view at s (what the kept world would give);
- recent: the view at t-4 (what the running state last saw, one second ago);
- control: a random earlier beat of the same piece at a heading >= 40 deg away (recall must depend on the direction).
Bars, written before: recall miss <= 0.80 x recent miss AND recall miss <= 0.85 x control miss, on >= 100 such beats.
MET -> a kept world keyed by direction (and place) is built into the world model next, priced for memory on the glasses.
NOT MET -> direction alone does not key the world at this eye; the next price keys by place and time of day before any build.
