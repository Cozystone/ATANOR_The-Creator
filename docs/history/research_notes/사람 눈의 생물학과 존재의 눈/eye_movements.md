# Human eye movements and active vision: a fact base for a learned gaze on smart glasses

Design target recalled for the reader: head-mounted camera; head turns known from an IMU; the being picks which column of a 64-wide view its 64x64 sharp fovea crop looks at, about 4 times a second; only reward = own bodily wholeness; learning progress is a sanctioned drive.

Marking used below: **[read]** = the number was read in the source this session (full text or abstract). **[cited, not re-read]** = a standard figure attributed to the named paper, whose full text was not opened this session; the writer should keep these as "commonly reported" rather than verified. **[contested]** = sources disagree.

## Q1. Saccades, fixations, microsaccades, pursuit, VOR, eye-head coordination

### Takeaway
People make about 2-3 saccades per second with fixations of about 200-300 ms (longer, up to seconds, in real tasks); small gaze shifts are made by the eyes alone, and the head joins from about 20-25 deg; the VOR keeps gaze steady during head turns with a ~10 ms latency. Microsaccades (<~0.2-0.25 deg) are real but their function is still debated.

### Cited Findings
**Rate and fixation durations**
- In scene viewing, Tatler et al.'s Figure-2 data (22 observers x 120 images x 5 s, 39,638 saccades) work out to ~15 saccades per 5 s, i.e. ~3 per second; one observer made 129 fixations in 60 s (~2.2/s). [read; the per-second figures are a calculation from the paper's numbers] — [Tatler, Hayhoe, Land & Ballard 2011, J Vis 11(5):5](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- In real-world tasks fixations range from a few tens of ms to several hundred ms, "and sometimes several seconds". [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Reading: fixations typically ~200-250 ms (average ~250 ms), saccades 20-50 ms depending on distance. [read, via Rayner-lab reviews] — [Rayner 2009 / Schotter, Angele & Rayner (search excerpts)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818)
- Scene perception: a typical 5 deg saccade takes ~40-50 ms; viewers need ~150 ms of each fixation to process a scene normally. [read] — [Rayner 2009 review](https://pages.ucsd.edu/~bkbergen/cogs200/Rayner-Bartlett.pdf); [Rayner, Smith, Malcolm & Henderson 2009, Psych Sci](https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818)
- Scene-viewing mean fixation ~300-330 ms (vs ~225-250 ms in reading) is the commonly quoted Rayner (1998/2009) figure. [cited, not re-read: the search did not surface the exact number] — [Rayner 2009 review](https://pages.ucsd.edu/~bkbergen/cogs200/Rayner-Bartlett.pdf)

**Amplitudes and main sequence**
- Saccade duration rises ~1.4 ms/deg in a head-restrained monkey example; human slopes 1.5-3 ms/deg; rhesus peak velocity approaches ~900-1000 deg/s. [read] — [Freedman 2008, Exp Brain Res 190:369](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
- Functional saccade limit ~35 deg even though the mechanical eye range is ~±40-45 deg. [read] — [Freedman 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
- In tea making, saccades under 2.5 deg are very rare (gaze jumps object to object; fine corrections are skipped). Gaze within ~3 deg of an obstacle was enough and such saccades were not corrected (Johansson et al. 2001). [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Driving (Land & Lee 1994): ~50% of fixations of three drivers fell within an area ~3 deg wide. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)

**Microsaccades**
- Amplitude < ~0.2 deg ("less than a quarter or a fifth of a degree"). [read] — [Hafed, Chen & Tian 2015, Annu Rev Vis Sci (PMC4667031)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667031/)
- The superior colliculus (SC) plays a causal role in generating microsaccades; its discharge resembles that for large saccades. [read] — [Hafed et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667031/)
- Peri-microsaccadic effects span ~200 ms (±100 ms); post-microsaccadic suppression of visual responses up to ~100 ms; SC visual-motor neurons suppressed ~30%, purely visual SC neurons ~15%. [read] — [Hafed et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667031/)
- In high-acuity tasks microsaccades relocate gaze to cope with photoreceptor inhomogeneity in the fovea (i.e. they act as tiny purposeful saccades). [read] — [Hafed et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667031/)
- **[contested]** "The functional role of fixational eye movements in perception is controversial ... evidence for and against" (the fading-prevention view championed by Martinez-Conde vs. the view that microsaccades are just small purposeful saccades). [read, abstract] — [Martinez-Conde, Macknik & Hubel 2004, Nat Rev Neurosci 5:229](https://www.nature.com/articles/nrn1348)
- Rate of ~1-2 per second during fixation and fading (Troxler) when retinal motion stops are the standard claims of that review. [cited, not re-read] — [Martinez-Conde et al. 2004](https://www.nature.com/articles/nrn1348); [Martinez-Conde & Macknik 2013 review](https://www.nature.com/articles/nrn3405)

**Eye-head coordination and VOR**
- Monkeys with eyes centred: gaze shifts of ~5-20 deg are made almost entirely by the eyes (head <5 deg); the head begins to contribute at ~20-25 deg; beyond ~45 deg the head contribution rises with slope ~1. [read] — [Freedman 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
- Head contribution depends on where the eye already sits in the orbit: with eyes deviated toward the target the head joins for shifts <20 deg; with eyes deviated away, shifts >30 deg can be made eye-only. [read] — [Freedman 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
- Timing: in a triggered gaze shift the saccade starts 25-40 ms before the head; for large or predictable shifts the head can start first. [read] — [Freedman 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
- VOR latency ~10 ms; visual feedback latency 40-50 ms (longer than many saccades). [read] — [Freedman 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
- **[contested]** VOR during gaze shifts: some studies say it is off for shifts >~30 deg; Tabak et al. 1996: gain reduced up to ~50% but never zero; Freedman et al. 1998: near-unity gain throughout; Cullen et al. 2004: 10-80% suppression depending on subject. Review states "no consensus". [read] — [Freedman 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)

**Smooth pursuit**
- Infant/adult pursuit numbers (latency ~100-150 ms, gain near 1 up to ~30 deg/s in adults) were not found in a source read this session — see Gaps.

### Inferences
- A ~4 Hz column choice on the glasses is close to the human 2-3 Hz saccade rhythm; nothing in the human data argues for going faster.
- Humans avoid tiny corrective jumps in natural tasks (<2.5 deg very rare; ~3 deg "good enough"). For a 64-column view, a learned cost per move would naturally suppress 1-2-column jitters, matching human economy.
- Eye-in-orbit position governs whether the head joins: the being's fovea crop position relative to the frame centre plays the role of orbital eccentricity; IMU head turns that re-centre the view are the analogue of the head contribution. The being could learn to let the wearer's head carry large shifts and keep its own moves small.
- The VOR analogue on glasses is cheap: subtract the IMU-predicted image shift from the crop position at every beat (a fixed, fast reflex like the ~10 ms VOR), leaving only the "where to look" decision to learning. Whether this reflex should be hand-fixed or learned is a design choice; biologically it is innate but calibrated by cerebellar learning (see Q2).

### Gaps
- Exact adult smooth-pursuit latency/gain and the classic main-sequence fit (Bahill, Clark & Stark 1975) were not re-read; quote only as "commonly reported".
- Human (not monkey) natural statistics of gaze-shift size with free head on head-mounted trackers (e.g. Einhäuser et al., 't Hart et al.) were not retrieved.
- Microsaccade rate in humans (~1-2/s) and the fading timescale were not read in a source this session.

## Q2. Corollary discharge, saccadic suppression, remapping, and cancelling self-motion

### Takeaway
The brain sends a copy of each eye-movement command from the superior colliculus through the mediodorsal thalamus to the frontal eye field; this copy lets FEF neurons shift their receptive fields before the eye moves and lets the next saccade be planned correctly. For head motion, the vestibular nuclei (not the sense organs) cancel the expected consequences of active head turns using an internal model, not the raw motor command alone.

### Cited Findings
- Sommer & Wurtz 2002 (Science): a pathway SC -> MD thalamus -> FEF carries signals encoding upcoming saccades; inactivating it impairs sequential (double-step) saccades. [read, via review abstract] — [Sommer & Wurtz 2008, Annu Rev Neurosci 31:317](https://scholars.duke.edu/publication/742377)
- Sommer & Wurtz 2006 (Nature 444:374): FEF neurons use corollary discharge to shift their visual receptive fields before saccades; interrupting the thalamic corollary discharge impairs this spatial processing in single FEF neurons — first causal link between corollary discharge and visual processing. [read, abstract] — [Sommer & Wurtz 2006](https://scholars.duke.edu/publication/742380); [PDF](https://pages.ucsd.edu/~msereno/107B/readings/07.06-DirectThalFEF.pdf)
- The 2008 review frames this circuit as a model for corollary discharge in other primate sensory systems. [read] — [Sommer & Wurtz 2008](https://scholars.duke.edu/publication/742377)
- Saccadic suppression is selective: low-spatial-frequency luminance patterns are suppressed during saccades, while high-spatial-frequency and colour-only (equiluminant) patterns are not suppressed and are even enhanced — interpreted as suppression of the magnocellular stream. [read, abstract] — [Burr, Morrone & Ross 1994, Nature 371:511](https://www.doi.org/10.1038/371511A0)
- **[contested]** Neurophysiology in LGN/V1 has not established selective magnocellular suppression; the magno account is still debated. [read, search excerpt] — [PMC6773104](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773104)
- Same logic at microsaccade scale: ~100 ms post-movement suppression of SC visual responses (30% / 15%). [read] — [Hafed et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667031/)
- Vestibular nuclei neurons, but not primary vestibular afferents, distinguish active from passive head movement; an internal model of the sensory consequences of active head motion selectively suppresses reafference at the vestibular nuclei (Roy & Cullen). [read, excerpts] — [Roy & Cullen 2004 (PMC6730417)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6730417); [Cullen 2012 review (PMC3311467)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3311467)
- The neck motor command alone (efference copy) is not sufficient to cancel; cancellation requires a match between expected proprioceptive feedback and actual feedback (efference copy + proprioception + otolith integration). [read, excerpts] — [Cullen 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3311467); [Carriot, Brooks & Cullen (PMC3888934)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3888934)
- The vestibular cerebellum combines motor and vestibular signals to tell self-generated from external motion; the integration is plastic during VOR motor learning (Sadeghi, Minor & Cullen). [read, excerpts] — [Cullen 2023 review (PMC10591839)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10591839)

### Inferences
- For the glasses being, two separate self-motion copies exist: (a) its own fovea-move command (corollary discharge analogue) and (b) the wearer's head turn from the IMU (vestibular analogue). Human data suggest both should feed prediction of the next frame so that image change caused by "me / my body" is discounted before it counts as surprise or learning progress. This matches the project's "own effect" bedrock.
- Cullen's result says cancellation works only when expected and actual feedback match — i.e. a learned forward model, not a subtraction of the command. A learned predictor of "frame given IMU + my crop move" is the biologically closer design.
- Saccadic suppression suggests not learning from (or down-weighting) the beat in which the crop jumped, especially for coarse/motion (magno-like) input; the parvo-like fine detail need not be suppressed. The project's magno/parvo split maps onto this directly.
- Remapping suggests the being should carry its memory of "what was where" across its own crop moves (shift memory by the commanded displacement), rather than re-learning after each jump.

### Gaps
- Timing of perisaccadic remapping (FEF RF shift begins ~50-100 ms before saccade onset in Sommer & Wurtz 2006) was not read in full text.
- Duration of saccadic suppression psychophysically (~50 ms before to ~50-100 ms after onset) is standard but not verified this session.
- MST's role in cancelling self-motion optic flow was not covered.

## Q3. Inhibition of return

### Takeaway
After attention leaves a location, returning to it is slowed; IOR is a foraging aid that biases search toward new places. It is well established (Posner & Cohen 1984; Klein 2000 review), but the exact timing figures below are cited rather than re-read.

### Cited Findings
- Klein's 2000 TICS review (4:138-147, doi 10.1016/S1364-6613(00)01452-2) is the standard review; IOR was discovered by Posner & Cohen (1984) and named by Posner and colleagues. [read, metadata] — [Klein 2000 (via Wikipedia summary)](https://www.wikipedia.com/wiki/Inhibition_of_return); [Dukewich & Klein 2019 neuroscience review, Vision 3:58](https://doi.org/10.3390/vision3040058)
- Standard timing: early facilitation at short cue-target intervals (<~200-300 ms), turning into inhibition from ~300 ms and lasting ~3 s; IOR proposed as a "foraging facilitator". [cited, not re-read] — [Klein 2000](https://www.wikipedia.com/wiki/Inhibition_of_return)
- Microsaccade direction flips after a cue: first biased toward the cued location, then opposite to it; whether microsaccade modulation alone can produce capture and IOR "remains to be demonstrated". [read] [contested] — [Hafed et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4667031/)

### Inferences
- The project's gaze v2 result (move cost made return .27 -> .017) shows return avoidance can emerge from costs without an IOR rule. Human IOR's seconds-long time course suggests the "used-up information" of a place should recover within seconds, not stay used-up forever — consistent with learning progress decaying for a column and coming back as the world changes.
- With fixations 10x too long in gaze v2, human data (200-400 ms typical, seconds only during task-locked waits) give a concrete target band: at 4 beats/s, a median stay of ~1-2 beats, a tail to ~8-12 beats during task holds.

### Gaps
- Primary IOR timing numbers (Posner & Cohen 1984; Klein 2000 Fig.) were not opened; treat as commonly reported.
- IOR in free natural viewing (vs. cueing paradigms) — e.g. Smith & Henderson "facilitation of return" — was not retrieved; this is [contested] in the literature (people do re-fixate often in scenes).

## Q4. Priority maps, saliency, surprise, information seeking

### Takeaway
Bottom-up saliency predicts where people look only modestly (ROC ~0.55-0.65) and fails badly in real tasks; surprise does better (ROC ~0.7, 72% of shifts to above-average surprise), and humans choose fixations that gain information close to an ideal Bayesian searcher (~70% efficient in categorisation). The modern view is gaze as reward- and uncertainty-driven active sensing.

### Cited Findings
- Salience models: ROC areas for fixated vs. control locations ~0.55-0.65 (0.5 = chance), "modest"; oculomotor biases alone predicted fixations better than a homogeneous salience model; object-level information beat image salience. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Up to 34-56% of eye movements on screens are best explained by a bias to the screen centre (Vincent et al. 2009). [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Virtual walking (Rothkopf et al. 2007): ~15% of human fixations fell on the background, while a salience model predicted >70%. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Predictive power of salience for walking footage described as "vanishingly small" (Cristino & Baddeley 2009). [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Tatler et al. propose gaze allocation by reward maximisation and uncertainty reduction; in Sprague et al. 2007's model, the agent re-evaluates which task to serve every 300 ms and looks at one location at a time. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Bayesian surprise = how much an observation shifts the observer's beliefs (KL divergence), regardless of rarity. In TV/video-game viewing, 72% of gaze shifts went to locations more surprising than average, 84% when restricted to locations all observers chose. [read] — [Itti & Baldi 2009, Vision Res 49:1295](https://ilab.usc.edu/publications/Itti_Baldi09vr.html); [NIPS 2005 version](https://proceedings.neurips.cc/paper_files/paper/2005/file/0172d289da48c48de8c5ebf3de9f7ee1-Paper.pdf)
- Surprise predicts gaze with ROC ~0.7 vs inter-observer ~0.8, simple intensity contrast ~0.6, chance 0.5. [read] — [Baldi & Itti 2010, Neural Networks](https://ilab.usc.edu/publications/Baldi_Itti10nn.html)
- Ideal Bayesian searcher: humans achieve nearly optimal search performance (choosing next fixation for maximum information) even though they integrate information poorly across fixations. [read, abstract] — [Najemnik & Geisler 2005, Nature 434:387](https://www.nature.com/articles/nature03390.pdf)
- **[contested]** Later work: observers fail to adapt fixation strategy trial by trial to target frequency or peripheral difficulty; a stochastic account (sample from typical saccade vectors) has been proposed as an alternative. [read, excerpts] — [Clarke, Hunt et al. (search result)](https://www.uni-marburg.de/en/irtg1901/study-program/seminars/nowakowskaclarkehunt.pdf)
- Active sensing in categorisation (gaze-contingent apertures): scan paths use already-gathered information and knowledge of pattern statistics; fixation selection ~70% efficient vs. Bayesian optimum; performance improved markedly when an optimal Bayesian active sensor chose locations. [read, abstract] — [Yang, Lengyel & Wolpert 2016, eLife 5:e12215](https://elifesciences.org/articles/12215)
- Gottlieb & Oudeyer 2018 review: sampling policies depend on preferences over cognitive states, including attitudes toward uncertainty and **learning progress**, and types of information. [read, abstract] — [Gottlieb & Oudeyer 2018, Nat Rev Neurosci](https://dx.doi.org/10.1038/s41583-018-0078-0); [Gottlieb, Oudeyer, Lopes & Baranes 2013, TICS (PMC4193662)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4193662)
- Priority map in SC/FEF/LIP (Fecteau & Munoz 2006, TICS) combines salience and relevance into one map read out by the saccade system. [cited, not re-read]

### Inferences
- Do not give the glasses being a hand-made saliency map: in human natural tasks salience barely predicts gaze. A learned value over columns, driven by expected information gain / learning progress plus whatever predicts wholeness, is what human data support (Tatler et al.'s reward + uncertainty framework).
- Itti & Baldi's surprise must be belief-change, not novelty; for the being this should be the change in its own world model's belief after the fovea look, net of self-caused change (Q2). Pure rarity (Shannon) is the wrong signal.
- Humans are only ~70% efficient and integrate poorly across fixations; a learned gaze need not be optimal to be human-like.
- Head-mounted centre bias (Q5) plus the screen centre bias (34-56%) mean a "look straight ahead" baseline will already match a large share of human gaze; any learned policy should be compared against a centre-column baseline, not random.

### Gaps
- Fecteau & Munoz 2006 and Itti & Koch 2000 were not opened this session.
- Meaning maps (Henderson & Hayes 2017) vs. salience numbers not retrieved.

## Q5. Gaze in natural tasks and daily life

### Takeaway
In everyday tasks almost every fixation serves the current action: the eyes go to the next object ~0.5-1 s before the hand, fixate "just in time", rarely look at irrelevant things once the task starts, and learn new priorities (e.g. risky pedestrians) within a few encounters. Head-mounted views show a strong head-centred centre bias.

### Cited Findings
- Tea making: eye movements usually precede motor actions; almost every act is guided and checked by vision; gaze reaches a target ~0.5-1 s before the object is manipulated; the "object-related act" is the basic unit of behaviour. [read, abstract and citing papers] — [Land, Mennie & Rusted 1999, Perception 28:1311](https://robots-that-learn.github.io/resources/teamaking-land-mennie-rusted-1999.pdf)
- Before a task starts fixations split about equally between task-relevant and irrelevant objects; during the task essentially all fixations fall on task-relevant objects. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- After ~20 min of practice in a visuomotor task, eyes led the cursor by ~0.4 s (Sailer et al. 2005). [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Experienced drivers fixate points reached up to ~3 s later; learners fixate just ahead of the car. Ball players anticipate the bounce point by ≥100 ms. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Driving with stop signs (Shinoda et al. 2001): ~45% of fixations near intersections (gaze follows learned probability of relevant events). [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Walking among pedestrians (Jovancevic-Misic & Hayhoe 2009): people learn new gaze priorities within a few encounters, looking sooner and longer at risky (collision-course) pedestrians. [read] — [Tatler et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3134223/)
- Real-world walk to buy coffee with a mobile tracker vs. watching the same video in the lab: some centre bias but gaze spread over objects and people encountered; head-centred centre bias is even stronger than display-centred bias. [read, abstract and citing review] — [Foulsham, Walker & Kingstone 2011, Vision Res 51:1920](https://core.ac.uk/download/84341656.pdf); [citing review PMC4447601](https://pmc.ncbi.nlm.nih.gov/articles/PMC4447601)
- Land's 2006 review covers reading, drawing, typing, music, tea/sandwich making, ball sports, driving, walking, eye-head-body coordination, eye-action timing. [read, outline only; PDF text not extractable] — [Land 2006, Prog Retin Eye Res](https://www.cis.rit.edu/pelz/scanpaths/papers/eye-movements-every-day-life-land-2006.pdf)

### Inferences
- For the glasses: the wearer's hands and the objects about to be handled are the strongest human gaze targets; a learned gaze whose value rises for columns where the wearer's hands/next object will be ~0.5-1 s later would mirror the eye-leads-hand pattern. This must be learned from prediction (what will change soon), not wired as "look at hands".
- Rapid priority learning (a few encounters for risky pedestrians) is the human benchmark for how fast a gaze value should adapt to events that matter to the body — directly relevant to a wholeness-only reward.
- Because the camera moves with the head, and humans point their head roughly at what they attend, the centre column already carries much of the wearer's attention; the being's own gaze adds value mainly in off-centre, just-in-time and look-ahead fixations.

### Gaps
- Exact proportion of task-irrelevant fixations in tea/sandwich making (often quoted as <5%) and Land's per-object fixation durations could not be extracted (PDF unreadable).
- Quantitative centre-bias spread for head-mounted trackers (e.g. SD of gaze in head frame) not retrieved.

## Q6. Development

### Takeaway
Young infants have slow, "sticky" gaze: under ~4 months latencies are long and disengaging from a fixated stimulus is hard; by ~4 months disengagement from static stimuli is largely in place, though competition still costs time.

### Cited Findings
- Kulke, Atkinson & Braddick (67 infants, 1.2-9.1 months, fixation-shift paradigm): mean latency 572 ms without competition, 941 ms with a competing central stimulus; under-4-month group (mean 2.34 mo) 895 ms vs over-4-month group (mean 6.03 mo) 648 ms; the competition penalty shrinks with age (interaction F(1,1944)=27.55, p<.001). [read] — [Kulke et al. 2015, PLoS One (PMC4666405)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4666405/)
- Sticky fixation (no shift within 5 s) was rare (<2% of trials), more frequent with competition and in younger infants. [read] — [Kulke et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4666405/)
- Infants in the first 2-4 months show long latencies or no shift off the central target (sticky fixation); by ~4 months problems disengaging from static stimuli have largely dissipated, but may persist longer for dynamic stimuli (Hood & Atkinson 1993; Bronson 1994). [read, secondary] — [Kulke et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4666405/)
- First saccades undershoot: landing ~9.5 deg (<4 mo) vs ~11.8 deg (>4 mo) for a 12.9 deg target. [read] — [Kulke et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4666405/)
- Johnson's model ties the onset of smooth pursuit, sticky fixation and attention-directed saccades to the maturation of cortical pathways over subcortical (SC) control. [read, secondary] — [Kulke et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4666405/)
- Adult saccade latency to a sudden target is ~200 ms (cited as comparison in this literature). [cited, not re-read]

### Inferences
- A newborn-like gaze that stays too long and disengages slowly is a normal developmental stage, not a failure; the gaze v2 "fixations 10x too long" resembles a 1-2-month infant. Human development suggests disengagement improves with maturation of a separate "leave now" signal (cortical control over SC), which for the being could be the learning-progress drop at the current column growing in weight with experience.
- Infant latencies fall from ~900 ms to ~650 ms across the first half-year; a staged gaze whose stay shortens as its world model improves would match.

### Gaps
- Smooth-pursuit maturation numbers (pursuit appears ~6-8 weeks, gain rising through first months) were not found in a source read this session.
- Infant fixation durations in free viewing and adult latency numbers not verified.
