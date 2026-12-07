> **Superseded for order by [ROADMAP_RECHECK_1208.md](ROADMAP_RECHECK_1208.md)** (2026-12-08: debugging and integration phase D, growth first). Kept as history; the vision parts still hold.

# Project map (2026-12-06) - read this first when re-orienting

Founder: "이참에 프로젝트 전체 한번 쫙 훑어. 너도 무한 기억력이 아닐테니까." Governing document: `VISION_CHECK_1206.md`.
Older plans (`EMERGE_PLAN.md` to 11-29, `CURRENT_STATE.md` 11-27, `tools/creator/ROADMAP_history_*`) are history.

## Where things are
| path | what | state |
|---|---|---|
| `tools/og_*.py`, `atanor_os/OUTER_LOOP_THEORY.md` | outer-loop main line (one being file across lives) | **active** - latest OG-anchor-move MET (:3420) |
| `glasses/` | the being on Rokid glasses: `glass_life.py`, `being_core.py` (copy of the OG lineage, older), eye app `relay-android/`, checks `*.md` | **active** |
| `glasses/device_snap/` | what actually runs on the glasses (older than the PC copy) | reference - patch the device in place |
| `atanor_os/emerge/` | the Mind / body-contract line: `mind.py` (Mind.wear), `body_contract.py` (PathOrgan = innate place), `going.py`, `place.py` (4D memory organ) | dormant since 12-01 |
| `atanor_os/RONATA.md`, `JARVIS_ROADMAP.md` | J1-J4 colleague gates | waiting (official 0/4; J1 one act met on 7701-7712) |
| `atanor_os/SEALED_SEEDS_1206.md`, `tools/sealed.py` | second sealed set, guarded | unused |
| `docs/`, `evidence/`, `packages/`, `scripts/`, `atanor_os/results/`, `rebuild/` | September - mid-November eras | history |
| `tools/creator/export.py` | public repo export (scrub regexes, LOKI/ASTRA/HARDWARE_VISION excluded) | in use |

## Lines of work
- Room3d / emerge room line: dormant (gate 2 not passed, 2 of 5 tries). Crafter: closed (capped exit). MineDojo / MineLand:
  closed (G1 not met). Laptop body: dormant. LOKI: dormant (private; paths only).
- OG line: OG2 -> OG-cross PASS -> OG-shown / carry / colleague MET -> OG-quota closed -> memory beyond a life (M1-M4) ->
  OG-one closed (two misses) -> record-use price (flip = weight drift) -> OG-anchor MET -> OG-anchor-move MET (moving
  anchor = design, design-general).
- Glasses: size scan (carry S, nothing beats copy); stage check NOT MET (uninformative); 1-3 s layer NOT MET (change target
  running); distance stage 1 / 1b NOT MET (waits for a recorded walk); ear stage 1 MET, stage 2 owed (stand, 3-min blocks);
  wants check 2 registered; eye app v0.41 (menu, calibration tab, ear, keep-adb, Termux wake, SSH 8022).

## Organs that exist (inventory 2026-12-06)
- **4D memory** `emerge/place.py:24` PlaceMemory - passed G1-G3 alone (EMERGE_PLAN :2683), wired into the Self it showed no
  use and was removed (:2701, :3319). Needs integer content labels and grid steps - room/Crafter-specific.
- **Innate place** `emerge/body_contract.py:48` PathOrgan - D33b MET, L1d MET; body-general in form (cell units).
- **Going** `emerge/going.py:45` - learned map + hindsight skill on the place code.
- **Body contract / Mind.wear** `emerge/body_contract.py`, `emerge/mind.py:868` - grafts eye/core/value across bodies.
- **OG one-file being** `tools/og_one.py:27` OneBeing (1,685 state, ~91k weights), records + night + moving anchor.
- **Glasses being** `glasses/being_core.py:50` DaySlotBeing (694 state) - same lineage as OneBeing, older.

## Why ONE MIND is not yet one (blockers, from the inventory)
1. The glasses run DaySlotBeing, not OneBeing (port needed; og_one imports CUDA room code).
2. **No bedrock on the glasses**: felt = 0, store = 0, so records and night traces never write (ties to wants check 2).
3. No boundaries (OneBeing's boundary is a zero act; the glasses always send an inferred act).
4. Its acts are inferred from the head, not chosen; "hand" does not exist on the glasses.
5. Place: PathOrgan wants per-beat forward/side/turn in cells; glasses give steps, compass, gyro; OneBeing has no input slot.
6. The 4D memory needs labels; the glasses have a forward view only.
7. Three code lineages (Mind/body-contract; OG; glasses copy) - `wear` cannot move weights between them.
8. No audio input in either being.  9. GPU RL growth vs CPU night JEPA on the device.  10. Device code drift.

## Next (from VISION_CHECK, refined by the inventory)
1. Port OneBeing (+ moving anchor) into `glasses/being_core.py` on CPU, proven equal to `og_one` on the same inputs.
2. Give the glasses body its bedrock (wants check 2: heat / battery in whole()) and its boundaries (taken off, night) -
   without them the main-line memory has nothing to write.
3. Kept-world price on lived glasses memory (registered, not yet run).
4. Self marker 1 on real life.  5. Ear into the being after the stand cost.  6. Shared-looking overlay (outline only what the being attends, from its own attention / own carving - joint attention made visible).  6b. Mouth on the glasses (CHIMERA priced, babbling, own vs other sound).  7. Sealed J1 several-acts read.
