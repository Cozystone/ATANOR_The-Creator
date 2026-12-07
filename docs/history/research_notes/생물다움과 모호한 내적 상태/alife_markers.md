# Artificial life and robotics attempts at lifelike agents, and behavioural markers of lifelikeness (no feeling claims)

Scope note: about 20 tool calls. I read full text for the Playground paper (Oudeyer & Kaplan, EpiRob-era version) and Maye et al. 2007. Most other items come from abstracts, publisher pages or search summaries, and are marked as such. Items from background knowledge without a fetched source are listed under Gaps, not as findings.

## Q1. Curiosity-driven developmental robotics (IAC, learning progress, Playground; Gottlieb & Oudeyer 2018)

### Takeaway
The intrinsic signal in Intelligent Adaptive Curiosity (IAC) is *learning progress*: the drop in prediction error, compared with the error in similar past situations. On an AIBO in the Playground experiment, this signal alone produced a self-organised sequence of stages: babbling, then looking, then undirected biting and bashing, then object-directed action, then object-specific affordances. Peer vocal interaction appeared later in the 2007 IEEE version. The sequence is similar across runs but never identical, so individuality shows up as a by-product. The motor primitives, the high-level sensors and the stage labels were all designed by hand.

### Cited Findings
- **What IAC computes.** IAC rewards "the decrease of errors in predicting the consequences of its actions". The decrease is measured against the error rate "in similar sensorimotor contexts in the past rather than ... immediately preceding" contexts. The aim is to avoid the "white-noise TV" trap: plain novelty or error-seeking agents "stare fascinated" at snow, and agents that maximise error *change* get stuck alternating between predictable and unpredictable states. — [Oudeyer, Kaplan et al., Playground paper (PDF)](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/oudeyer.pdf)
- **Setup.** A Sony AIBO sits on a baby play-mat with one bitable toy and one bashable toy.
  - Three motor primitives (head turn, bash, crouch-bite), controlled by 5 continuous parameters.
  - Three binary high-level sensors: object seen (Ov), something in mouth (Bi), oscillation (Os).
  - Under random action, "in a vast majority of cases nothing would happen". — [same](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/oudeyer.pdf)
- **Stages observed.**
  - Phase 1: random exploration / body babbling.
  - Phase 2: stops biting and bashing, mostly looks around.
  - Phase 3: much biting and bashing, not aimed at objects.
  - Phase 4: looks at objects; acts toward them without matching action to object.
  - Phase 5: discovers object-specific affordances. In some periods, coordinated bite-toward-bitable or bash-toward-bashable actions are "30 times more frequent" than under random selection.
  - Successful biting and bashing is described as an "emergent side effect ... not a preprogrammed task". — [same](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/oudeyer.pdf)
- **Variability across runs.** "Two developmental sequences are never exactly the same, and the number of phases sometimes changes a bit or intermediary phases are sometimes exchanged." The authors compare this with children who crawl before sitting, or the reverse. The division into 5 phases is "created by us" for exposition. — [same](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/oudeyer.pdf)
- **Bibliographic record.** The 2007 journal version is Oudeyer, Kaplan & Hafner, IEEE Trans. Evolutionary Computation 11(2):265–286. A 2016 review (Oudeyer & Smith) says the learner "successively discovers ... object affordances and vocal interaction with its peers" (an adult teacher robot). — [Oudeyer & Smith 2016 (PDF)](https://cogdev.sitehost.iu.edu/labwork/oudeyerSmithTopics16.pdf); [EPFL record](https://infoscience.epfl.ch/record/115468?ln=en)
- **Prior systems.** The authors say earlier novelty or curiosity systems had not shown "a developmental sequence comprising more than one stage" without human intervention or a change in the environment. — [Playground PDF](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/oudeyer.pdf)

### Inferences
- **Marker: a stage sequence.** A shift in action-type frequencies over time windows (every 100 actions in Playground), normalised against a random-action baseline. It is cheap and directly comparable to the Playground figure.
- **Marker: individuality in stage order.** Same order in outline, different in detail, across seeds or lives. "Identical sequences every run" is a puppet-like signature.
- **For ATANOR.** "Learning progress" here matches the being's second bedrock (progress of its own learning). Playground offers a published template for a stage plot.

### Gaps
- I could not read the run count or statistics in the 2007 IEEE version.
- I did not fetch Gottlieb & Oudeyer 2018 (Nat Rev Neurosci 19:758–770, "Towards a neuroscience of active sampling and curiosity"). Its content is not verified here.
- Reported limits from the literature, from memory and unverified: hand-built motor primitives and sensors, and region-splitting that does not scale well to high dimensions.

## Q2. Autonomy and enactivism: Di Paolo 2005, Barandiaran et al. 2009, Ashby homeostat

### Takeaway
On the enactive view, an agent differs from a controller in three ways. It is a self-produced individual. It, not the environment, is the source of its interaction (asymmetry). It regulates that interaction relative to norms set by its own viability (adaptivity). Autopoiesis alone gives all-or-nothing survival. Adaptivity adds *graded* regulation relative to the viability boundary, which grounds sense-making and teleology.

### Cited Findings
- **Di Paolo 2005.** Adaptivity is the capacity of an organism to regulate itself with respect to the boundaries of its own viability. It is proposed to supplement autopoiesis so as to ground intrinsic teleology and sense-making, and it "leads to more articulated concepts of behaviour, agency, sense-construction, health, and temporality". — [Phenomenology and the Cognitive Sciences (Springer)](https://link.springer.com/doi/10.1007/s11097-005-9002-y); [abstract mirror](https://openevo.eva.mpg.de/literaturebase/di-paolo-2005-autopoiesis-adaptivity-teleology-agency/2/)
- **Barandiaran, Di Paolo & Rohde 2009, three conditions for minimal agency.**
  - Autonomous individuality.
  - Interactional asymmetry: the agent modulates its coupling.
  - Normativity: modulation according to norms.
  
  Published in Adaptive Behavior 17(5):367–386. — [SAGE](https://journals.sagepub.com/doi/10.1177/1059712309343819); [open copy](https://philarchive.org/archive/BARDAI-6); [summary](https://researchspace.auckland.ac.nz/handle/2292/52890)
- **Contested.** A 2025 arXiv critique argues these properties are frame-dependent and that the paper merges normativity with adaptivity. — [arXiv 2502.04403](https://arxiv.org/html/2502.04403v1)
- **Follow-up.** Barandiaran & Moreno 2008 extend adaptivity "from metabolism to behavior" (Adaptive Behavior 16(5)). — [listed with Di Paolo search results](https://openevo.eva.mpg.de/literaturebase/di-paolo-2005-autopoiesis-adaptivity-teleology-agency/2/)

### Inferences
- **What can be measured as behaviour.**
  - Asymmetry: the share of the agent–world coupling changes the agent initiates (for example, transfer entropy agent→world vs world→agent).
  - Adaptivity: graded corrective action that grows as the agent nears its viability limit, as opposed to a single threshold reflex.
  - ATANOR's whole() = 1 − mean squared deficit is a viability-distance variable. Adaptivity predicts that corrective effort scales with deficit before collapse.
- **Ashby's homeostat** (ultrastability: random re-parameterisation whenever an essential variable leaves its bounds) is the classic example of a controller that achieves viability *without* individuality or asymmetry. It is a useful lower baseline.

### Gaps
- I fetched no primary source on Ashby's homeostat (Design for a Brain, 1952/1960). The description above is from general knowledge.
- I read only the abstracts of Di Paolo and of Barandiaran et al.

## Q3. Homeostatic and "feeling" robots; spontaneous robots; scripted affect

### Takeaway
The robots that look most lifelike share two features: their behaviour is driven from inside by regulated variables or endogenous nonlinear dynamics, and their action sequences are not scripted. Examples are the Cañamero-lab homeostatic robots, the chaotic-itinerancy robots of Tani and of Ikegami, and Lipson's self-modelling robots. Robots with hand-authored affect displays, such as Kismet, read as expressive but puppet-like. Man & Damasio is a perspective piece and has no experiment behind it.

### Cited Findings
- **Man & Damasio 2019** (Nature Machine Intelligence 1:446–452, Perspective). The proposal is soft robots with multimodal homeostatic sensing ("feeling analogues"), on the argument that high-level cognition is "an outgrowth of resources that originated to solve the ancient biological problem of homeostasis". The claimed benefits are functional ("acting as if they have feeling"). This is a proposal; no robot was built. — [Nature MI PDF](https://www.nature.com/articles/s42256-019-0103-7.pdf); [Science News coverage](https://www.sciencenews.org/article/will-to-survive-might-take-artificial-intelligence-next-level)
- **Cañamero lab.**
  - Lewis & Cañamero 2016 (Adaptive Behavior) asks whether pleasure acts as a hedonic quality or as a reward in a homeostatic, motivated autonomous robot.
  - Hickton, Lewis & Cañamero 2017: artificial hormones modulate *sensing* rather than the response. For example, tissue-damage perception is amplified so that action selection picks threat behaviours.
  - Lones, Lewis & Cañamero 2018 (IEEE TCDS): hormone-driven "epigenetic" long-term modulation of perception and actuators.
  
  — [Lewis & Cañamero 2016](https://uhra.herts.ac.uk/id/eprint/14033/1/Accepted_Manuscript.pdf); [Hickton et al. 2017](https://uhra.herts.ac.uk/handle/2299/19469)
- **Bongard, Zykov & Lipson 2006** (Science 314:1118): a starfish robot infers its own body model and recovers after damage.
- **Chen, Kwiatkowski, Vondrick & Lipson 2022** (Science Robotics 7:eabn1944): a robot learns a visual self-model of its whole morphology from joint angles alone. Training used point clouds from 5 depth cameras. The model is accurate to about 1% of the workspace, and it supports damage detection and recovery. — [arXiv 2111.06389](https://arxiv.org/abs/2111.06389v2); [Columbia news](https://www.engineering.columbia.edu/about/news/robot-learns-imagine-itself)
- **Namikawa, Nishimoto & Tani 2011** (PLoS Comput Biol): deterministic chaos in the slow layer of a hierarchical RNN produces spontaneous sequencing of action primitives stored in the fast layer, on a Sony humanoid. The primitives were taught; their *sequencing* is spontaneous. — [PMC3197631](https://pmc.ncbi.nlm.nih.gov/articles/PMC3197631)
- **Chaotic itinerancy** is defined as random transitions among multiple quasi-attractors. Inoue, Nakajima & Kuniyoshi 2020 design spontaneous behavioural switching this way. — [arXiv 2002.08332](https://arxiv.org/abs/2002.08332v1)
- **Ikegami / Ishiguro "Alter" (2016).** Each joint has its own CPG; the CPGs are loosely and nonlinearly coupled, so periodicity breaks down into chaotic motion. Mode switches are influenced by proximity, humidity, sound and temperature sensors. Sources are press only; the Izhikevich-neuron detail is unverified (Boing Boing). Alter3 (Masumori, Maruyama, Ikegami 2021) adds imitation of people with memory of motion sequences, shaped by spontaneous neural dynamics. — [Engadget](https://www.engadget.com/2016-07-30-japan-humanoid-alter-robot.html); [ITmedia (JP)](https://www.itmedia.co.jp/pcuser/spv/1607/30/news020.html); [Frontiers Robot. AI 2020/21](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.532375/pdf)

### Inferences
- **Puppet-like vs lifelike, as a working rule.** A system reads as a puppet when its outward expression is mapped directly from a designer's table (stimulus → face). It reads as lifelike when the same outward variety arises from inner regulated variables and endogenous dynamics that the observer cannot predict but that are *structured* (see Q5: heavy tails, long-range correlation).
- **Hormone-as-perceptual-gain (Cañamero) maps onto mood-like persistence.** A slow internal variable that biases perception for minutes is measurable without any feeling claim.
- **For ATANOR.** A learned self-model is reportable as a marker on its own: "picks out its own body", and recovers after a body change. It matches the existing self-markers.

### Gaps
- **Kismet (Breazeal).** No source fetched. Treat "scripted affect" as my characterisation, not a cited finding. Breazeal's own papers describe an appraisal-based emotion system; whether it counts as "puppet-like" is contested.
- **Braitenberg vehicles** (1984, Vehicles, MIT Press). Not fetched. The well-known point is that simple sensor–motor wiring gets read as "fear" or "love" by observers: attribution without inner state.
- Kiryazov's work was not retrieved.
- No numerical results for the Cañamero robots were retrieved.

## Q4. ALife open-endedness: novelty search, Lenia, Soros & Stanley; why it plateaus

### Takeaway
Dropping fixed objectives (novelty search) helps on deceptive problems, but open-ended systems in practice exhaust local novelty and stop producing new kinds of things. Sustained novelty remains an unsolved problem, even in rich substrates such as Lenia.

### Cited Findings
- **Lehman & Stanley 2011** (Evolutionary Computation). Novelty search, which ignores the objective, "often evolves objectively superior behavior" compared with objective-driven evolution in a deceptive 2D maze. The ALIFE 2008 version shows novelty search reaching the maze goal. — [ECJ 2011 PDF](https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf); [ALIFE 2008 slides](https://www.eecs.ucf.edu/~gitars/cap6671-2010/Presentations/lehman_alife08.pdf)
- **Plateau.** "Novelty search often plateaus when local novelty is exhausted, failing to reach distant, unexplored regions" (in Lenia exploration). — [arXiv 2506.02990](https://arxiv.org/html/2506.02990v1)
- **Lenia.** A continuous generalisation of the Game of Life. Random search tends to produce patterns that "explode or evaporate quickly". Quality-diversity search shows "some characteristics" of open-ended evolution. Foundation-model-driven search found it "hard to sustain novelty" in Lenia and Boids. — [arXiv 2406.04235](https://arxiv.org/html/2406.04235v1); [arXiv 2412.17799](https://arxiv.org/pdf/2412.17799)

### Inferences
- **The developmental analogue of a plateau** is an agent whose learning progress goes flat everywhere, so behaviour settles into a fixed repertoire. A useful lifelikeness marker is whether new behaviour clusters keep appearing over a lifetime (cumulative distinct-behaviour count vs time, and whether the curve saturates).

### Gaps
- Chan 2019 Lenia (Complex Systems 28(3); arXiv 1812.05433) was not fetched directly.
- Soros & Stanley 2014 (Chromaria; four proposed necessary conditions for open-ended evolution) was not fetched. Its conditions are not verified here.

## Q5. Behavioural measures of lifelikeness without feeling claims

### Takeaway
Several measures from animal and human research could be computed directly on an agent's log:
- spontaneous temporal structure (heavy-tailed, Lévy-like intervals; long-range correlation, with DFA α ≠ 0.5; nonlinearity against surrogate tests);
- individuality across identical starts (persistent, non-heritable idiosyncrasy);
- mood-like carry-over (an outcome shock biases later valuation);
- offline consolidation leading to insight;
- observer ratings (Godspeed animacy; Heider-Simmel-type cues).

I found no single published, validated battery for *lifelikeness of artificial agents*. Godspeed is the nearest standard, and its animacy subscale has validity problems.

### Cited Findings
- **Spontaneity and temporal structure (Maye, Hsieh, Sugihara & Brembs 2007, PLoS ONE 2:e443).**
  - Setup: tethered Drosophila in a featureless or simple arena, 13 flies per group, 30-minute flights, yaw-torque spikes sampled at 20 Hz.
  - Inter-spike intervals are heavy-tailed. Lévy exponent μ is in the Lévy range (1 < μ < 3); near 2 for the uniform-texture group.
  - Deviation from randomness exceeds Poisson controls (GRIP test, H(3, N=52)=17.2, p<0.0007).
  - Shuffle surrogates reject a memoryless origin (p<0.0001).
  - RMS-fluctuation α differs from 0.5 in all fly groups (p<0.001), indicating long-range correlations.
  - Weak but consistent nonlinear forecast gain (S-map).
  - A tuned agent that reproduced the fly-like output lacked the nonlinear signature.
  - Interpretation: an endogenous, unstable, nonlinear "initiator" rather than noise on an input/output system.
  - Caveats: tethered preparation, small samples, nonlinearity "rather low".
  
  — [PMC1865389](https://pmc.ncbi.nlm.nih.gov/articles/PMC1865389)
- **Individuality across identical starts.** Buchanan, Kain & de Bivort 2015 (PNAS): individual left/right turning biases occur in every genotype tested, including inbred isogenic strains. They persist for the fly's lifetime, are not heritable, and their magnitude maps to central-complex columnar neurons. Large-scale follow-up: 80 million decisions from 183,000 flies in Y-mazes. A newer preprint reports that handedness also drifts spontaneously, over timescales from seconds to a lifetime. — [PMC4450378](https://pmc.ncbi.nlm.nih.gov/articles/PMC4450378); [Princeton 183,000 flies](https://collaborate.princeton.edu/en/publications/precise-quantification-of-behavioral-individuality-from-80-millio/); [eLife reviewed preprint 103585](https://elifesciences.org/reviewed-preprints/103585v1)
- **Mood-like persistence (Eldar & Niv 2015, Nat Commun 6:6149).** A chance win or loss on a wheel of fortune biased the later valuation of slot machines, while explicit estimates of payout probability did not change. The bias is in perceived reward value, and striatal BOLD showed the same bias. RL model: mood multiplies perceived reward, producing self-reinforcing instability. Later paper: "mood as representation of momentum" (Eldar, Rutledge, Dolan & Niv 2016, TiCS). — [PMC4338993 / Nat Commun](https://link.springer.com/article/10.1038/ncomms7149); [momentum](https://cris.huji.ac.il/en/publications/mood-as-representation-of-momentum/)
- **Insight after sleep (Wagner, Gais, Haider, Verleger & Born 2004, Nature 427:352).**
  - Number-reduction task with a hidden shortcut rule.
  - More than twice as many participants found the rule after sleep as after wake, regardless of time of day.
  - A later review describes sleep as tripling insight over a base rate of about 20%.
  - The exact percentages were not confirmed here.
  
  — [Nature](https://www.nature.com/articles/nature02223); [PubMed](https://pubmed.ncbi.nlm.nih.gov/14737168/)
- **Animacy from motion (Scholl & Tremoulet 2000, TiCS 4(8):299–309).**
  - Simple moving 2D shapes yield percepts of causality and animacy that are fast, automatic and stimulus-driven.
  - Cues include self-propulsion (Premack) and velocity or direction changes that look non-Newtonian (Tremoulet & Feldman 2000).
  - Contested: a 2006 review argues the "irresistible" claim is overstated.
  
  — [Scholl & Tremoulet PDF](https://www.Gwern.net/doc/philosophy/mind/2000-scholl.pdf); [Yale demos](https://perception.yale.edu/Brian/demos/Causality-Basics.html); [Frontiers 2013 citing Tremoulet & Feldman](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00365/pdf); [2006 critique (UCL)](https://www.ucl.ac.uk/brain-sciences/sites/brain_sciences/files/6_2006_ActaPsyc.pdf)
- **Observer questionnaire (Bartneck et al. 2009, Godspeed, Int J Soc Robot).**
  - Five semantic-differential scales on 1–5 items; the animacy items include dead/alive and inert/interactive.
  - Alphas reported in later studies: animacy 0.70–0.76 (one study 0.91); anthropomorphism 0.86–0.93.
  - Contested validity: in a factor analysis with N=215, anthropomorphism and animacy items cross-loaded.
  
  — [Bartneck page](https://www.bartneck.de/publications/2009/measurementInstrumentsRobots/); [GMU HRI scale database](https://hriscaledatabase.psychology.gmu.edu/attitudes/attributes/2024/10/31/Godspeed.html)

### Inferences — candidate battery for a small embodied agent (log-only, no feeling claims)
1. **Spontaneity.** In a constant or featureless room (night, or no stimuli), does the agent still act? Measure:
   - inter-action-onset intervals: heavy-tail fit (μ), compared with exponential and Poisson;
   - DFA α on action or heading time series (≈0.5 means noise; 0.5 < α < 1 means long-range correlated, 1/f-like);
   - shuffle and Poisson surrogates, and a GRIP-style randomness test.
   
   Following Maye et al., a fixed-noise controller of matched rate is the control.
2. **Individuality.** Run N lives from identical weights and seeds that differ only in the world. Compute between-individual vs within-individual variance of stable traits (turn bias, preferred place, exploration rate). Report repeatability (ICC). Following de Bivort, also check that the traits persist across days and drift slowly.
3. **Mood-like carry-over.** After a forced run of wholeness gains or losses (a "wheel of fortune" shock unrelated to the current choice), measure the bias in later choice or approach for minutes, while the agent's prediction of outcome frequency stays unchanged (Eldar & Niv design).
4. **Stage sequence and novelty growth.** Action-type frequencies per window normalised against a random baseline (Playground). Track cumulative distinct behaviour clusters, and whether they plateau (Q4).
5. **Breakdown under depletion.** As whole() approaches its limit, does behaviour become more variable or more rigid, and does corrective effort scale with the deficit (Di Paolo adaptivity)? I found no published index; this is a design proposal.
6. **Offline consolidation leading to insight.** After a night or replay phase vs an equal awake period, the probability of finding a hidden shortcut (Wagner et al. analogue).
7. **Observer animacy.** Blind raters watch trajectory clips (agent vs matched-statistics noise vs scripted controller) and rate them on Godspeed animacy items, or pick which is "alive" in a two-alternative choice (a Turing-like animacy test). Report the effect size against the scripted control. Note Godspeed's validity limits.

### Gaps
- **Lévy foraging in animals is contested.** Viswanathan 1999 vs Edwards 2007 on albatrosses; Humphries 2010 on context dependence. Not fetched, so not cited.
- **1/f noise in human behaviour** (Gilden 1995; Van Orden; Wagenmakers critique) was not fetched.
- I found no published, validated "lifelikeness index" or battery for artificial agents beyond Godspeed.
- I found no study measuring individuality across identical-seed artificial agents.
- I found no published measure of "breakdown under depletion" in robots.
- Turing-like animacy tests for robots (for example, discriminating robot vs human motion) were not retrieved.
