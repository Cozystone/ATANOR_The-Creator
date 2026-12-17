# Newborn eye and head: what humans are born with, and what the camera being gets (2026-12-13)

Founder 12-13: "사람을 더 연구해서 어느 정도까지를 능력으로 줘야 하나 보고 그렇게 줘 봐. 최대한 모방해."
Rule kept (founder 12-12): an innate part only where infant evidence shows it is there at birth; everything else must be learned.
Extends DEVELOPMENTAL_MAP.md (11-25). Body: tools/cam_being/cam_being_flow.py (home camera; the canon retina eye_gpu.py is used unchanged).
Sources are the standard developmental literature cited by author; not re-checked one by one here.

## Born with it -> given (structure innate; numbers set to the NEWBORN level; calibration learned where humans learn it)
| capacity | evidence at birth | how the being gets it |
|---|---|---|
| vestibulo-ocular reflex (eyes counter-rotate when the head turns) | doll's-eye reflex in neonates; gain tuned by the cerebellum for life | when its own head turns, the fixation moves the other way by a gain it LEARNS per direction from how far the picture actually shifted (phase correlation). Starts at 0: first turns are uncompensated, as a miscalibrated reflex. The camera has no vestibular organ, so the reflex is driven by its own motor command (efference) - a stated deviation |
| optokinetic reflex (eyes follow whole-field motion) | present at birth (asymmetric until ~3 months) | when the whole view slides and it sent no turn (it was moved), the fixation follows the measured slide |
| saccades: present but slow and short | newborn latency long (~0.5-1 s); hypometric "staircase" saccades landing short, then corrected (Aslin & Salapatek 1975) | an eye jump at most every 0.6 s; it lands 80% of the way and corrects with the next jump. The canon reflex's target is applied as such jumps (newborns track movers with saccades) |
| no smooth pursuit | smooth pursuit appears ~6-8 weeks | the canon reflex's tick-by-tick glide is replaced by the jumps above |
| inhibition of return | present in newborns (Valenza, Simion & Umilta 1994) | a place just looked at is held back for ~2.5 s (in view coordinates; cleared by a head turn) |
| top-heavy preference (the newborn face bias) | newborns look longer at face-like and at top-heavy patterns (Johnson & Morton 1991; Simion et al. 2002; Turati 2002) | a weak pull of the eye toward places whose surround has more contrast in its upper half. Decides the 11-25 "face bias" open item as YES at newborn strength (founder: 최대한 모방) |
| narrow visual field | detection field about +-30 deg at birth, widening over months (Mohn & van Hof-van Duin 1986) | eye-jump targets only within +-30 deg of the camera's 110 deg view; the whole frame still reaches magno |
| low acuity | ~1 cycle/deg at birth (Dobson & Teller 1978) | already there: the 320 px view over 110 deg is ~1.5 cycles/deg - nothing added |
| eye-head synergy (big gaze shifts recruit the head) | gaze shifts beyond the comfortable eye range bring the head along; neonates turn head with eyes in orienting (evidence moderate in newborns) | when the eye has stayed far out (> 20 deg) the head turn that way gains worth - a pull, not a command; the mind still weighs it |
| habituation | present at birth (and before) | already there (glimpse memory, noise floor) |
| learning own contingencies | newborns change sucking to get a voice they want (DeCasper & Fifer 1980) | already there (the foretellers learn what its acts do) |

## 12-17: moved into the canon eye (founder: "통합해서 RetinaGPU 개선해 놔. 신생아 눈 층 바뀐 것들까지")
The eye parts above now live in `atanor_os/emerge/eye_gpu.py` (RetinaGPU, `newborn=True` or ATANOR_NEWBORN=1; off by default, and then
output and fixation equal the old canon exactly - checked 0.0 difference). Moved: saccade latency / hypometric staircase / no pursuit,
inhibition of return, +-30 deg field, top-heavy pull, learned VOR (GPU phase correlation, within 0.1 px of cv2), look to the unexplained,
eye-head pull. Added: OKR (follow a whole-view slide when it sent no turn), never coded before. What to look at (newness) stays the
being's: it passes scores to choose(). The camera beings (cam_being_flow / octo, stopped) still carry their own copy; switch them over
when they are woken. The A1 colour attention (ATANOR_ATTEND) is separate and stays off.

## Not born with it -> not given (must be learned, or matures later)
| capacity | evidence | in the being |
|---|---|---|
| object unity by common motion | newborns do NOT see a partly hidden rod as one (Slater et al. 1990); 2-4 months do (Kellman & Spelke 1983; Johnson & Aslin 1995) | not given. Whether "things" form from its own experience is to be measured (the founder's "does it know I'm there when I'm still?") |
| object permanence | contested in infants (chicks hold it - DEVELOPMENTAL_MAP) | not given |
| motion direction selectivity | ~7 weeks (Wattam-Bell 1991) | not given; the magno foreteller learns motion from scratch |
| smooth pursuit, accurate saccades, wide field | weeks to months | newborn values now; a later stage changes them only after its classic task is passed (07: stages by tasks, not dates) |

## Born with it, but another body part or another day
- turning to sounds (newborns, Muir & Field 1979): the camera has a microphone; an ear is a separate step.
- sleep-wake states and consolidation in sleep: newborns sleep most of the day; a sleep pressure is a separate step (ties to night consolidation).
- looming blink (~1 month), Moro/startle: not on this body.

## Also fixed in the same change (a measuring fault, not a capacity)
The foreteller's predicted view after a turn is blurrier than any real view, so it always looked "new" (~0.5) and the head shuttled between two
known views. Now a turn's newness is the predicted view's newness MINUS the predicted "stay" view's newness (same blur on both sides).

## Next: two eyes (founder 12-14: "눈 두 개 다는 것도 계획에 넣고. 그래서 양안으로 세계를 배우고 단안일 때도 양안처럼 인지할 수 있게")
Born with it: two eyes (~6 cm apart). Not born with it: stereopsis (appears ~3-5 months) and the pictorial depth cues (size, occlusion,
shading, texture, motion parallax), which infants use from ~5-7 months - plausibly taught by binocular experience.
- Give: two eye cameras on the head, ~6 cm apart, each with the canon retina; vergence as two more acts (eyes turn in/out), like
  newborns whose vergence is poor at first. Nothing tells it what disparity means.
- Let grow: depth from the two eyes' difference (its foretellers predict one eye's view from the other's and from its acts).
- The founder's goal, as a test: after binocular living, close one eye (feed the same picture to both, or blank one) and measure
  whether its depth judgement - e.g. how far to reach for the cube, or which of two things is nearer - stays close to its
  binocular judgement. Binocular experience teaching monocular depth is the self-supervised route (cf. depth learned from stereo
  pairs); here it must come from the being's own life, not a training set.
- Order: mirror test -> SO-101 transfer -> hand regard / anticipatory gaze (body space) -> two eyes -> reach and grasp (palmar
  grasp reflex, touch) -> quadruped -> humanoid.

## Check before the next step (12-14 night, Claude): anticipatory gaze cannot pass by construction yet
The planned body-space step was "does the eye go to where the hand WILL be before it moves". Checked the arm being's code first
(oracle-ceiling rule): the eye's jumps come only from the motion reflex (retina.look) and glimpse newness + top-heavy pull; nothing
the foretellers expect reaches the eye. So a perfect learner would still score ~0 - the measure is not worth running as is.
Choice for the founder (not built): (a) let the eye's newness include "where my foreteller expects change next" (expectation-driven
attention; infants show anticipatory looks from ~3-4 months, learned - the route, not the result, would be given); or (b) keep the eye
reflex-only and skip anticipatory gaze, going straight to two eyes.
