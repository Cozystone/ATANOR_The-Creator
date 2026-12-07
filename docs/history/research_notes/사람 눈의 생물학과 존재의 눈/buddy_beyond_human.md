# Buddy's eye beyond human vision: blind spots, complementary attention, machine advantages, generality, active-vision economy, joint attention

Scope note: 15-call budget. Each finding below has a source I opened or that a search surfaced. Where only a secondary summary was found, this is marked. Numbers I could not verify are listed under Gaps and not stated as fact.

## 1. Human blind spots a companion could cover (inattentional/change blindness, tunnel vision, lost objects, lifelogging aids)

### Takeaway
People reliably miss large, unexpected events when their attention is on a task: about half miss the gorilla, and changes cut by a blank take seconds of search. The effect comes from attention, not from the eye, so a second observer whose "attention" is spread differently can cover it. Wearable-camera memory aids (SenseCam) helped memory-impaired users recall events, but only with active review. Without rehearsal the gain faded.

### Cited Findings
- Simons & Chabris (1999, *Perception* 28:1059-1074) repeated Neisser's selective-looking task. Many observers counting basketball passes failed to notice a woman with an umbrella or a person in a gorilla suit, both clearly visible for several seconds — [Simons & Chabris 1999 PDF](https://moodle2.units.it/pluginfile.php/242405/mod_resource/content/0/Simons1999.pdf); [APA Monitor summary](https://www.apa.org/monitor/apr01/blindness).
- Reported miss rates vary by condition. APA's summary says "half" missed the gorilla. A secondary study guide gives the gorilla as noticed by 42-50% depending on condition, and the umbrella woman as noticed more often than the gorilla (65% vs 44%). The commonly quoted "~50% miss" is a fair summary; an exact single figure depends on condition (task difficulty, opaque vs transparent) — [APA Monitor](https://www.apa.org/monitor/apr01/blindness); [tutor2u (secondary)](https://www.tutor2u.net/psychology/reference/simons-and-chabris-1999).
- Contested point: whether inattentional blindness is a failure of perception or a failure of memory, i.e., seen but not remembered/reported — [Lumen/Noba chapter](https://courses.lumenlearning.com/suny-hvcc-cogonitivepsychology/chapter/failures-of-awareness-the-case-of-inattentional-blindness/).
- Rensink, O'Regan & Clark (1997, *Psychological Science* 8:368-373), flicker paradigm: when a brief blank separates an original and a modified image, identifying changes "becomes extremely difficult, even when changes are large and made repeatedly." A verbal cue naming the changed item made identification much faster, so the limit is attention, not visibility. Changes to "central interest" items were found faster than changes to "marginal interest" items. The authors conclude people do not build a complete, detailed representation of the scene, and that change perception needs attention, which without local motion signals is guided by high-level "interest" — [Rensink abstract](https://www.cs.ubc.ca/~rensink/flicker/abs.97.3a.html); [paper PDF](https://homepage.villanova.edu/diego.fernandezduque/Teaching/CognitivePsychology/Lectures_and_Labs/s3Attention/sReading/Rensink_etal_97.pdf).
- Flicker on-times are typically 200-600 ms, separated by blanks, and trials run up to 60 s or until response — [Rensink review "Vision & Attention"](https://www.cs.ubc.ca/~rensink/publications/download/Vision&Attention-RR.pdf) (search snippet; blank duration cut off).
- Key mechanism for a machine: the blank (or a saccade, blink, or cut) masks the local motion transient that would otherwise pull attention to the change.
- Tunnel vision under cognitive load is contested. Ringer et al. (2016, *J. Vision*) set "tunnel vision" against "general interference." A review reports moderate tunnel effects (a load × eccentricity interaction) in that work, while an age study favoured general interference. Wolfe et al. (2019) found the cognitive-load manipulation had "minimal effects" on detecting brake lights. Narrowing of the useful field of view (UFOV) under workload is a common concept, but the effect size is not settled — [Ringer et al. 2016](https://www.ksu.edu/psych/research/loschky/Ringer_et_al_2016.pdf); [Gaspar et al. 2016](https://www.ksu.edu/psych/research/loschky/Gaspar_et_al_2016.pdf); [Wolfe et al. 2019](https://doi.org/10.3758%2Fs13414-019-01795-4); [driver-attention review, arXiv 2104.05677](https://arxiv.org/pdf/2104.05677).
- Gaspar et al. (2016) built a gaze-contingent dynamic UFOV measure that detected short-lived UFOV changes caused by cognitive load in a realistic simulator — [Gaspar et al. 2016](https://www.ksu.edu/psych/research/loschky/Gaspar_et_al_2016.pdf).
- SenseCam (Microsoft Research) is a wearable camera that takes pictures automatically, presented at UbiComp 2006 (Hodges et al.) — [SenseCam UbiComp 2006](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/09/sensecam-ubicomp-2006-camera-ready.pdf).
- Berry et al. (2007) case study "Mrs B": severe anterograde amnesia after limbic encephalitis. Reviewing SenseCam images as a pictorial diary improved her recall of recent events more than a written diary. A later paper from the group reports that the written diary did not cue recall as well, and that without ongoing rehearsal the events were quickly forgotten — [MSR slides 2007](https://www.microsoft.com/en-us/research/wp-content/uploads/2007/07/6-BPS-National-PSIGE.pdf); [MSR paper page](https://microsoft.com/en-us/research/?p=163388); [Berry 2009 JNNP neural basis](https://owenlab.uwo.ca/pdf/2009-Mar-Berry-JNNP-The%20neural%20basis%20of%20effective%20memory%20therapy%20in%20a%20patient%20with%20limbic%20encephalitis.pdf).
- Browne et al. (2011, *Memory*): reviewing SenseCam images of recent events over two weeks, with recall tested up to six months later against a written-diary control, gave a "powerful boost" to autobiographical recall, with secondary quality-of-life benefits — [MSR Memory 2011](https://microsoft.com/en-us/research/wp-content/uploads/2011/01/Memory.pdf).
- Sellen et al., "Do life-logging technologies support memory?" (CHI 2007): critical framing. Images act as cues for remembering, not as a replacement for memory — [MSR PDF](https://microsoft.com/en-us/research/uploads/prod/2007/09/Do-life-logging-technologies-support-memory.pdf) (title only confirmed by search; content not opened).

### Inferences
- The buddy's main added value is not sharper eyes but different attention. It runs a cheap whole-frame change detector that keeps working while the wearer is absorbed, which directly targets the inattentional and change blindness mechanisms (no motion transient means no capture of attention).
- Lifelogging evidence says to store selectively and support review/rehearsal (cue-based recall), not to keep an archive. This fits the founder's rule that memory must stay bounded: keep cue-like keyframes ("bookmarks") at events, and bring them up later.
- Since the tunnel-vision effect size is contested, a "peripheral guard" should be judged by its own measured help to the wearer, not justified by assumed human narrowing.

### Gaps
- Exact Simons & Chabris per-condition percentages (the paper's Table 1) and Rensink 1997 detection times were not extracted (the PDF was not machine-readable here).
- Found no reliable primary source quantifying "where did I put my keys" failures (time lost searching for objects); widely quoted survey figures are commercial and were not verified.
- Hodges/Berry numeric recall curves were not extracted (shown only as graphs in slides).

## 2. Complementary attention: estimating where the wearer looks without an eye tracker, and looking where he does not

### Takeaway
A head-mounted camera can estimate the wearer's gaze moderately well from head motion plus hands/manipulation in the scene (Li, Fathi & Rehg 2013), and better with a learned temporal model of attention transitions (Huang et al. 2018). Head motion alone tracks gaze only over short spans. With such an estimate, the buddy can put its own "glimpses" in the complement of the wearer's predicted gaze.

### Cited Findings
- Li, Fathi & Rehg (ICCV 2013), "Learning to Predict Gaze in Egocentric Video": they compute head motion and hand location from egocentric video, combine them to estimate gaze without an eye tracker, and treat fixations as latent variables. They report beating saliency baselines "by a large margin" on public egocentric datasets (GTEA Gaze / Gaze+) — [CVF page](https://openaccess.thecvf.com/content_iccv_2013/html/Li_Learning_to_Predict_2013_ICCV_paper.html).
- From the same group's poster: large head motion is always accompanied by a large gaze shift, and head motion and horizontal gaze shift are linearly correlated — [GaTech poster](https://cbs.ic.gatech.edu/2013%20Student%20Posters/Learning%20to%20predict%20gaze%20in%20egocentric%20video.pdf).
- Secondary course summary: head motion tracks gaze shifts over short durations, so it does not predict gaze well on its own — [UT Austin slides (secondary)](https://vision.cs.utexas.edu/381V-fall2016/slides/verma_expt.pdf).
- Gaze helps action recognition. Secondary slides report 25-class action recognition rising from 29% to 32.8% with predicted gaze, and reaching 49% with true human gaze — [VT First-Person Vision lecture (secondary)](https://filebox.ece.vt.edu/~jbhuang/teaching/ece6554/sp17/lectures/First_Person_Vision-topic.pdf).
- Huang, Cai, Li & Sato (ECCV 2018), "Predicting Gaze in Egocentric Video by Learning Task-dependent Attention Transition": a hybrid of bottom-up saliency and a recurrent net that learns task-dependent attention transitions between fixations. It was evaluated on GTEA Gaze (17 sequences, 14 subjects) and GTEA Gaze+, and reported to significantly outperform prior methods — [CVF page](https://openaccess.thecvf.com/content_ECCV_2018/html/Huang_Predicting_Gaze_in_ECCV_2018_paper.html); [arXiv 1803.09125](https://arxiv.org/pdf/1803.09125).
- EGTEA Gaze+ (the extended successor) is used as a benchmark in the follow-up Mutual Context Network work, which jointly estimates gaze and action — [arXiv 1901.01874](https://arxiv.org/pdf/1901.01874).
- Correction to the brief: Huang et al. 2018 evaluated on GTEA Gaze/Gaze+, not EGTEA — [arXiv 1803.09125](https://arxiv.org/pdf/1803.09125).

### Inferences
- The buddy can learn a wearer-gaze estimator from its own IMU (head rotation) plus where hands and objects are in frame, with no pretrained model. The "teacher" would be moments of known gaze, such as when the wearer touches or picks up something (the manipulation point ≈ gaze). This matches Li et al.'s cues and is learnable from lived data.
- "Second pair of eyes" rule: the predicted wearer-gaze region gets low priority for novelty, and the periphery and behind-the-head-turn regions get high priority. A big head turn means the wearer's gaze moved too, so the buddy re-anchors.
- At 4 fps, saccade-scale gaze dynamics (~3-4 fixations/s in humans) cannot be resolved. The estimate is only a coarse attention region per frame.

### Gaps
- Exact AUC / angular-error numbers for Li 2013 and Huang 2018 were not extracted (the CVF PDF returned 403).
- No source found measuring how well a gaze estimator works at a low frame rate such as 4 fps.

## 3. Machine-vision advantages without pretrained models: wide field, recall, temporal integration, event-like change detection

### Takeaway
Event cameras show what change-only sensing buys: microsecond-scale timing, >120 dB dynamic range, and about 10 mW at die level, because a static scene produces almost no data. A 4 fps RGB camera cannot reach those latencies, but the principle (spend compute only where the signal changed) carries over cheaply as frame differencing with ego-motion compensation from the IMU.

### Cited Findings
- Gallego et al., "Event-based Vision: A Survey" (TPAMI 2020): temporal resolution "in the order of µs"; latency "about 10 µs on the lab bench, and sub-millisecond in the real world"; dynamic range 140 dB vs 60 dB for standard cameras (abstract), ">120 dB" in Sec. 2.2; die-level power "about 10 mW", some prototypes "<10 µW", embedded sensor+processing "100 mW or less" — [ar5iv 1904.08405](https://ar5iv.labs.arxiv.org/html/1904.08405).
- Event output is data-driven and depends on motion or brightness change. Stationary noise is about 0.03-0.2 events/pixel/s. Events give "neither absolute brightness nor spatially continuous data", and motion parallel to an edge produces no events. Early sensors were low resolution (DVS128, 128×128) and cost several thousand dollars — [ar5iv 1904.08405](https://ar5iv.labs.arxiv.org/html/1904.08405).
- Pixel bandwidth is about 3 kHz in bright light and about 300 Hz at 1000× lower light — [ar5iv 1904.08405](https://ar5iv.labs.arxiv.org/html/1904.08405).
- A separate 2024 FPGA survey estimates about 120 dB vs 50-60 dB for frame cameras (a more conservative figure) — [arXiv 2407.08356](https://www.arxiv.org/pdf/2407.08356).
- Event sensing cuts data by recording only scene changes — [arXiv 2502.18490](https://arxiv.org/pdf/2502.18490).

### Inferences (feasibility at 4 fps on a phone CPU)
- Feasible: (a) whole-frame low-resolution change maps every frame (frame difference after an IMU-predicted rotation warp), costing O(pixels) at about 80×48 resolution; (b) exact recall of whatever it chose to keep (bounded keyframe bookmarks); (c) consistent timing and clock-anchored memory; (d) integration across days during nightly offline learning (e.g., "this shelf usually has X").
- Not feasible: event-camera latency (250 ms frame interval vs ~10 µs) or HDR beyond the sensor. Fast events (a falling cup) will be aliased or missed.
- A wide field "all at once" is real: unlike a human fovea, the buddy can run a cheap detector uniformly over the whole frame, but only coarsely. Fine detail still needs a costly glimpse.
- Low-light and high-contrast scenes remain sensor-limited. Claims of "seeing better than the wearer in the dark" are not supported for a standard glasses camera.

### Gaps
- No source found here on ego-motion-compensated frame differencing cost on phone CPUs. This should be measured on-device, not quoted.
- The Rokid/AR1 camera's own dynamic range is unknown.

## 4. Generality across worlds: physical scenes vs screens; how humans read screens

### Takeaway
Human screen viewing is dominated by learned text-scanning habits (F-pattern: two horizontal sweeps plus a left-edge vertical scan, with first words of lines favoured). Screens lack parallax and depth, and are dense with small text. One eye for both worlds therefore needs a high-resolution fovea it can move over static layouts, and must learn screen structure from its own experience. Evidence that pixel-only self-supervised features transfer to UIs is thin. Existing UI models mostly use text or view-hierarchy metadata, or synthetic UI data.

### Cited Findings
- NN/g, F-shaped pattern (identified 2006): a horizontal scan across the top, a second shorter horizontal scan, and a vertical scan down the left. More fixations fall on the first words of lines. Sometimes the shape is an "E". It is the default when there are no strong cues, and it makes readers miss big chunks of content — [NN/g F-pattern](https://www.nngroup.com/articles/F-shaped-pattern-reading-web-content/); [NN/g 2017 update](https://www.nngroup.com/articles/f-shaped-pattern-reading-web-content-discovered/).
- The 2017 NN/g eyetracking study of 232 users found the pattern still holds on desktop and mobile. It is flipped in right-to-left languages, and other patterns exist (spotted, layer-cake) — [NN/g 2017](https://www.nngroup.com/articles/f-shaped-pattern-reading-web-content-discovered/); [NN/g text scanning patterns](https://nngroup.com/articles/text-scanning-patterns-eyetracking/).
- UI representation learning: UIBert (self-supervised alignment on unlabeled UI data) beat multimodal baselines by up to 9.26% across nine real UI tasks. DreamStruct trains on synthetic UIs and tests on real UI datasets, explicitly comparing this to robotics sim-to-real. WebUI reports that web data helps transfer — [DreamStruct arXiv 2410.00201](https://arxiv.org/pdf/2410.00201); [Screen2Vec arXiv 2101.11103](https://arxiv.org/pdf/2101.11103); [Lexi arXiv 2301.10165](https://arxiv.org/pdf/2301.10165).
- None of these measure transfer of pixel-only self-supervised features between physical egocentric scenes and screens — gap noted by the search itself; see sources above.

### Inferences
- What the buddy needs for screens: (1) a fovea fine enough for glyph-scale detail (text is the main content), (2) learned saccade habits over a 2D layout (left edge, top bar), driven by its own prediction error rather than a hard-coded F-pattern, and (3) no reliance on parallax or ego-motion cues for segmentation; on screens, change comes from the content (cursor, scrolling, pop-ups).
- Seen through the glasses, a screen is also a physical object (a bright rectangle with flicker or moiré). Seen by direct capture, it is a world of its own. The same eye should handle both through the same fovea/periphery contract, which matches the founder's "eye is general" rule.
- The buddy could exceed humans by scanning beyond the F-pattern, e.g., noticing a changed notification on the right edge that the wearer's F-scan skips (a direct change-blindness cover).

### Gaps
- No primary evidence found on whether self-supervised (non-pretrained, small) visual features learned in physical scenes transfer to screens, or the reverse. This should be measured as a registered diagnostic in ATANOR.
- Human reading-saccade numbers (fixation ~200-250 ms, saccade ~7-9 letters) were not sourced in this pass.

## 5. Energy-efficient active vision (foveation and attention to cut compute)

### Takeaway
Foveated sampling of about 10% of pixels gave about 10× faster processing at near-equal accuracy (−0.39% on ImageNet). Recurrent attention models (Mnih et al. 2014) make compute independent of image size, but did not scale to real-world images. For a 4 fps phone budget, foveation saves about one order of magnitude, not two. "100×" is not supported by what I found.

### Cited Findings
- Mnih, Heess, Graves & Kavukcuoglu (NIPS 2014), RAM: a recurrent network takes a sequence of bandwidth-limited, retina-like multi-resolution glimpses. The amount of computation "can be controlled independently of the input image size." It is trained with policy gradient (REINFORCE) because glimpse selection is non-differentiable. It beat a CNN on cluttered digits and learned to track in a toy control task — [arXiv 1406.6247](https://arxiv.org/abs/1406.6247).
- Limitation, stated in the follow-up (Ba, Mnih & Kavukcuoglu 2015): RAM was not shown to scale to real-world images or multiple objects — [arXiv 1412.7755](https://ar5iv.arxiv.org/html/1412.7755).
- Lukanov et al. (2021, *Front. Comput. Neurosci.*): a retina-inspired foveated input of 81×81 px is about 10% of a 256×256 image. It ran about 10.06× faster with 2.49× less memory on ImageNet, and 9.23× faster with 4.16× less memory on Core50. Accuracy fell only 0.39% (ImageNet) and 1.53% (Core50). On Core50 video, the foveated model beat full resolution (78.57% vs 76.94%). At 5% of pixels, accuracy fell 4.51% (ImageNet) and 8.57% (Core50) — [Frontiers 2021](https://www.frontiersin.org/articles/10.3389/fncom.2021.746204/full).
- Killick et al. (Glasgow): a differentiable foveated active-vision architecture beating prior foveated models by 1-3.5% on ImageNet100, compared at matched pixels and FLOPs — [Glasgow eprint](https://eprints.gla.ac.uk/307005/1/307005.pdf).
- "Look, Focus, Act" (2025): foveated patch tokenization for robot ViTs "drastically reduces computational overhead" and improves robustness to background distractors — [arXiv 2507.15833](https://arxiv.org/html/2507.15833v2).

### Inferences
- A practical budget for the buddy: a full low-resolution periphery every frame (cheap change map) plus 1-3 foveal glimpses per frame at 4 fps. The foveal crop dominates cost, and per Lukanov the saving is about 10× at ~10% pixels. Accuracy loss grows quickly below ~5% of pixels.
- Video helped the foveated model (Core50). Temporal accumulation of glimpses across frames is where foveation pays most, which suits a continuously living being.
- RAM-style learned glimpse policies are slow to train with REINFORCE. The being's own prediction-error or "drawn to where own prediction fails" bedrock (as in ALIVE_ODD) could choose glimpses instead, a hypothesis to test.

### Gaps
- No source found for "10-100×" savings as a general figure; about 10× is the sourced number.
- No measurements found of active-vision cost on phone-class CPUs at 4 fps.

## 6. Joint attention: making the companion's looking legible and helpful

### Takeaway
In HRI, a robot whose gaze is congruent with its reference (looking at the object it names) speeds human selection, and a robot that follows or anticipates the human's gaze improves joint-task performance and is seen as more competent. Incongruent gaze hurts, and attention drawn to the agent itself, rather than to the shared object, can lower performance. For a buddy without a face, "legible looking" means showing on the display what it is looking at, pointed at the shared object, not at itself.

### Cited Findings
- Admoni & Scassellati (2017, *J. HRI*) review: referential gaze is gaze directed at an object or location, and joint attention is sharing attentional focus on a common object. The review organises robot gaze research — [Admoni & Scassellati 2017](https://www.ri.cmu.edu/app/uploads/2018/01/admoni2017jhri.pdf).
- Huang & Mutlu (RO-MAN 2011): a robot that responds to joint attention improves task performance and is seen as more competent and socially interactive. When the robot anticipates the user's choice from their gaze, collaboration improves — [Huang & Mutlu 2011](https://sites.cc.gatech.edu/social-machines/papers/huang11-roman.pdf).
- When a robot gazes at an object while naming it, people pick the object faster than when it names the object without looking (Boucher et al. 2012; Huang & Mutlu 2012, cited in a congruence study). Incongruent gaze can hinder — [Saarland HRI'09 study](https://www.coli.uni-saarland.de/~masta/hri09.pdf); [Yale/Scaz lab paper](https://scazlab.yale.edu/sites/default/files/files/273-2310-1-PB.pdf) (via search summary; per-paper attribution not fully verified).
- A robot following the user's referential gaze sped up a collaborative sorting task, cut placement attempts, and needed fewer clarifications (Shi et al.) — [search-surfaced; PMC3925832](https://pmc.ncbi.nlm.nih.gov/articles/PMC3925832) (attribution to this exact URL not verified).
- Counterpoint (Perugia et al.): the more people gaze at the robot during a joint task, the worse they perform. Gaze toward the shared object, not toward the robot, best predicts engagement — [arXiv 2101.05028](https://ar5iv.labs.arxiv.org/html/2101.05028).

### Inferences
- The buddy's "gaze" should be shown as a pointer onto the shared world (a small marker on the 480×380 display at the object it attends to), not as an avatar face. This keeps the wearer's attention on the object (Perugia).
- Congruence matters: when the buddy signals something (sound or display), its visual marker must sit on the referenced object. A mismatch is worse than no cue.
- Following the wearer's estimated gaze (Section 2) is itself a joint-attention behaviour that people read as competence. The buddy should be seen to share his focus first, and only then point elsewhere. This fits the "coupling with wearer" fitness term (cost = display dismissed).

### Gaps
- No studies found on joint attention through head-worn displays (as opposed to embodied robots). Transfer from robot studies to an AR marker is an inference.
- Effect sizes for the HRI studies were not extracted.
