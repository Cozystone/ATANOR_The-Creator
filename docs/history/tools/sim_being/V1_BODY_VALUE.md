# V1: does value move choice when wholeness lives in the body? (registered 2026-12-14, before any value-on run)

Founder 12-14 asked "이런 가상 세계에서 본선의 난관들 뚫을 만한 포인트는 없으려나", then "1번 등록".

**The wall.** The main line's one wall: a learnt value does not move choice (D37, S4k, MineLand, D18). In those worlds wholeness changed
rarely and late, so value had little to learn from.

**The idea.** Here, the body's own state changes every second and depends on its acts: muscles tire under load and rest when slack,
and the torso leans.

## What is built (value_organ.py; hooks in sim_being_eye.py; VALUE unset = no change at all)

**Wholeness** is the main-line bedrock (founder 11-20): W = 1 − mean squared deficit. The deficits are only what a human body is born
feeling:
- each muscle's fatigue (muscle afferents III/IV), and
- the torso's lean from upright (vestibular), 45° counting as full.

There is no task, place or object in it.

**Value.** Founder 11-22 allows a value only if its reward is the being's own wholeness change.
- Q(state, act) is learnt by TD(0): reward = 100·ΔW, γ = 0.9.
- Replay holds 2,048 moments (bounded); one batch of 64 per step; target net synced every 100 updates.
- State = joint positions, felt fatigue, lean.

**Choice.** The existing drive (learning progress + own-effect + eye-head pull + noise) plus 0.5 · nz(Q(state, ·)). Nothing else
changes.

## Arms (each a whole life, same carried being `practice_state_g1d_life.pt`)

| arm | Q learns | choice uses |
|---|---|---|
| **use** | yes | Q |
| **off** | yes | nothing (the wall as it stands) |
| **shuffle** | yes | Q through a fixed permutation of acts (same extra noise, wrong mapping) |
| **oracle** (pricing only) | — | the best of the drive's top 8 acts by the real next-moment W, tried on a copy of the body |

**Common settings for every arm:**
- seated infant G1 (SCENE=g1d, INFANT=1, SYNERGY=1, ANCHOR=0.5, FOLLOW=0.25), MIRROR_WALLS=0
- SIDE=1: never touches the founder's viewers
- STEPS=1500

## Price (12-14, seed 31, 400 steps)

| arm | W, whole life | W, last half | moments at give-in | stays |
|---|---|---|---|---|
| off | 0.907 | **0.871** | 41 of 376 | 0 |
| oracle | 0.974 | **0.966** | 0 | 1 |

Gap = 0.095. The oracle stays active, so the bar below is reachable without doing nothing.

## Bars (read on sealed seeds 32, 33, 34 only)

The verdict reads the last half of life. Let G = W_oracle − W_off.

1. **Value moves choice to wholeness:** W_use − W_off ≥ 0.30·G on each sealed seed, with G from the oracle run on that seed.
2. **Not just noise:** W_use − W_shuffle ≥ 0.30·G on each seed.
3. **Not by doing nothing (guard):**
   - the use arm's stay share is ≤ 2× the off arm's + 2 percentage points;
   - the number of distinct acts it takes is ≥ 80% of the off arm's.

**Secondary, not a bar:** give-in moments use < off.

**MET** = 1 and 2 and 3 on all three sealed seeds. **NOT MET** otherwise, reported with numbers.

## Rules

- **Dev seed 31:** unlimited retries, but only for structural changes (dev-retries rule), never for number tuning. VALUE_W stays 0.5.
- **Sealed seeds:** each sealed seed is read once.
- **CPU load:** at most 3 side runs at once, at 3 threads each, beside the walking life.
- **No consciousness claim.** This is about whether choice follows the being's own bodily wholeness.

## Dev read, seed 31 (12-14, 1,500 steps each; not a verdict)

| arm | W, last half | moments at give-in | stay share |
|---|---|---|---|
| use | 0.865 | 136 of 750 | 0.3% |
| off | 0.875 | 170 of 750 | 0% |
| shuffle | 0.855 | 255 of 750 | 0% |

use − off = −0.010, against a gap of about 0.09 to the oracle (priced at 400 steps). Value changed choices but did not raise
wholeness. Give-in moments were fewer than off, but that is not the bar. **The wall shows here too.**

**Next, dev only (allowed: a structural diagnosis, no number tuning).** Does Q rank acts the way the real next-moment wholeness does?
At sampled states, compare Q(s, ·) with the oracle's peeked W over the drive's top 8 acts (rank correlation).
- If Q does not know → the reward or horizon is the problem: ΔW per step is mostly passive drift, and fatigue moves over 10–20 s
  against γ = 0.9 (about 2.5 s).
- If Q knows but choice still misses → the weighing in choice is the problem.

The sealed seeds wait for that.

## Diagnosis (dev seed 31, 12-14; VALUE=use, VALUE_DIAG=1, 1,500 steps)

Every 10th moment, Q's ranking of the drive's top 8 acts was compared with their real next-moment wholeness (each act tried on a
copy of the body).

| third of life | rank correlation Q vs real W | real W spread among the 8 | what Q's pick lost vs the best |
|---|---|---|---|
| first | 0.023 | 0.00061 | 0.00039 |
| last | 0.014 | 0.00109 | 0.00033 |

**Q does not know which act helps.** Its ranking is at chance, and its pick loses about half the available spread every moment.

Choosing the best of the 8 is worth a lot: the oracle ends life at 0.966 against 0.871. But each moment's act-specific difference is
small (about 0.001). The TD target is dominated by the passive drift of fatigue, so a TD value on 100·ΔW cannot pick that difference
out.

**Structural fix (dev, registered here before trying it).** A body prophet in place of TD:
- a foreteller of its own inner body, as its eye has foretellers of the picture;
- (body state, act) → next body state (fatigue, lean), learnt by plain one-step prediction on its own lived moments;
- choice adds VALUE_W · nz(wholeness of the predicted next body), so wholeness judges what the prophet foresees.

This is the main line's "prophet + judge" (Plan B: choose by imagination; not Dreamer). The oracle shows a perfect one-step prophet is
enough to reach the ceiling. The dev check is rank r > 0.3 and W above off. Then the sealed seeds 32–34, with the bars as registered
and "use" read as "prophet".
