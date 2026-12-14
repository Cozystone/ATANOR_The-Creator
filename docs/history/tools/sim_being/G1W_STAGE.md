# Wheeled G1 upper body: the main body line (registered 2026-12-14, before running)

Founder 12-14:
- "바퀴에 손 달린 상체 고정되는 애가 더 나았으려나";
- "응 그렇게 하자. 어지간해선 안 넘어지게. 실험 환경은 비슷하고";
- "지금 도는 애들은 좀 빨리 정리하자. 브라우저 뷰어에는 G1 상체 그것만 나오게 하고".

## Body (scene_g1w.py)
- **Base:** the official G1 with hands, seated on a cart that slides and turns but has no roll or pitch freedom, so it cannot fall.
- **Its joints:** a human-ranged waist (3), arms (7+7) and three-finger hands (7+7), plus a neck carrying the G1 head and the canon eye.
- **Wheels:** two acts, drive speed (±0.3 m/s) and turning (±0.8 rad/s), each in steps. It senses its actual speed and turn.
- **Whole-arm acts** (SYNERGY=1), each in both directions:
  - each arm reaching forward;
  - each hand brought toward the face;
  - each hand closing;
  - both arms reaching.
- 85 acts in all. Checked before running:
  - drives 0.58 m backward in 2 s, turns 178° in 4 s;
  - trunk stays upright with its arms flailing;
  - in a 120-step smoke run the eye rested on its mirror self 12% of the time.

## World
As the Go2's stage world, alone, with:
- a ring of 12 mirrors, radius 1.9 m;
- a table with a cube in front;
- a ball on the floor.

## Lives
3 fresh lives, SEED 0, 1 and 2, 4,000 steps each, **one after another**, so the viewer shows one G1 at a time.

## Reads
1. **Hand regard:**
   - eye time on its own body seen directly, first 30% vs last 30%;
   - how often a hand is in its view.
2. **Own-act foresight:** miss at 3,000–4,000 vs at 0–500.
3. **Mirror:** eye time on its mirror self, and act-specificity on the mirror self vs the background.
4. **Wheels:** how far the cart travels, and wheel acts vs arm acts over the life.

## Bars (each holds if at least 2 of 3 lives show it)
- **HAND REGARD:** last-30% eye time on its own body ≥ 5% AND above the first 30%.
- **FORESIGHT:** miss at 3,000–4,000 ≤ 0.8 × miss at 0–500.

## Old-version life (12-14 15:12-16:00, stopped at step 3025 of 4,000 for the two changes below; kept, no verdict)
- first 30% vs last 30%: eye on own body 11% -> 1%; mirror self 10% -> 9%; hands in view 0.50 -> 0.00; own-act miss 0.0563 -> 0.0816
- it roamed the whole ring; its wheel levers held their speed until it pushed them back, so it kept rolling and turning.

## Amendment (12-14, before the next lives; founder: "거울이 한 면만 뜨는 게 좀 아쉽긴 해. 그래서 얘가 계속 도는 건가? 원통형으로 한 번에 다 띄우면 안 되나")
1. ALL mirrors in view reflect at once (scene_g1w.paint_mirrors): MuJoCo draws one true reflection only, so each panel in front of
   the eye is painted with its reflection - the scene drawn from the eye's mirror image behind the panel, through the panel as an
   off-axis window, flipped left-right. Checked against MuJoCo's own reflection on a test scene (same layout). Panels are kept out
   of their own pictures (no mirror-in-mirror); masked observer renders mask the reflections too (self-in-mirror 2,355 px in a check).
2. Wheel levers spring back: each moment it does not push a wheel lever, that lever halves toward stop (like letting go).
Same reads and bars; 3 fresh lives, one after another.

## Result: the one life (SEED 0, painted ring, levers that spring back; 12-14 15:34-16:31)
Seeds 1 and 2 were not run (founder: carry this being on instead). So the "2 of 3 lives" rule cannot apply. Read for this one life:
| read | first 30% | last 30% | bar | this life |
|---|---|---|---|---|
| eye time on its own body (seen directly) | 27.2% | 25.4% | ≥ 5% AND above the first 30% | high throughout, not rising: NOT MET as worded |
| hands in its view | 0.53 | 0.13 | exploratory | fewer late |
| eye time on its mirror self | 14.6% | 25.0% | exploratory | rose |
| own-act foresight miss | 0.0380 (0–500) | 0.0217 (3,000–4,000) | ≤ 0.8× | 0.57×: MET |

The cart travelled 4.4 m in all.

Reading: it looked at its own body a lot from the start, a quarter of the time, and kept doing so. Its gaze moved toward its mirror
self (15% → 25%) while its hands came into view less. It foresaw its own acts much better by the end.

This life's save (practice_state_g1w_seed0.pt) is the being carried into the five-finger body.
