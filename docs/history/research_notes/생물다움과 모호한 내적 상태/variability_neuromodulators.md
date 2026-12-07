# Behavioural variability as a biological trait, and neuromodulators as gain/precision controls

Scope: why animal behaviour is variable rather than optimal-deterministic, which mechanisms produce the variability, and what that implies for a small embodied agent (no LLM, no pretrained model, reward = own bodily wholeness) that should develop lifelike variable inner states without hand-scripting them. Each finding ends with an "Agent:" line where useful.

Research budget note: about 17 tool calls. Several primary texts were read in full (Maye 2007, Buchanan 2015). Others were checked only at abstract or excerpt level; this is marked where it applies.

## 1. Spontaneous behaviour and intrinsic variability (Brembs, Maye, Lévy, 1/f, Faisal)

### Takeaway
Animals with no changing input still produce structured, non-random variability. In flies this variability has long-range correlations, heavy-tailed (Lévy-like) inter-event intervals and a nonlinear signature that only shows up when the generator runs in an unstable regime. It is better described as an endogenous, nonlinear "initiator" than as added noise. Brembs argues it is an evolved trait, because predictability is not evolutionarily stable. Noise in the strict sense (ion channels, synapses) also exists at every level and can help as well as hurt.

### Cited Findings
**Maye, Hsieh, Sugihara & Brembs 2007, "Order in Spontaneous Behavior", PLoS ONE 2:e443 (full text read)** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC1865389)
- Setup: female Drosophila, 24–48 h old, tethered at a torque meter, yaw torque sampled at 20 Hz, 30-minute flights.
- Groups (13 flies each): "openloop" (featureless white panorama, no feedback, the key test of spontaneous behaviour), "onestripe" (one black stripe, closed loop) and "uniform" (evenly dashed texture, closed loop).
- Torque "spikes" were detected after low-pass filtering, with at least 300 spikes required per fly. The inter-spike intervals (ISIs) were then analysed.
- Randomness test (GRIP: geometric random inner products, embedding dimension 3): Kruskal–Wallis H(3, N=52) = 17.2, p < 0.0007. All fly groups deviated more than a Poisson control (post-hoc p < 0.03), so simple random noise was rejected.
- ISI distributions in the openloop and uniform groups followed a Lévy distribution with 1 < μ < 3. The uniform group sat near μ ≈ 2, the value reported for freely flying flies.
- Surrogate test (correlation dimension against 1,000 shuffled surrogates): H(3, N=52) = 24.7, p < 0.0001. Fly data differed more than a Cox (doubly stochastic Poisson) control did (p < 0.02), so renewal processes were rejected as well.
- Long-range correlations: the RMS-fluctuation exponent α differed from ½ (uncorrelated) in all fly groups (p < 0.001). A linear branched-Poisson model failed to match. A nonlinear branched-Poisson model came closer but stayed below openloop (p < 0.005).
- Nonlinearity (S-map): forecast skill rose with the locality parameter Θ. The rise was weak in ISIs and stronger in raw torque, which indicates nonlinear dynamics.
- Key modelling result: an artificial agent of three coupled nonlinear oscillators reproduced the fly signature only with unstable parameters. The authors call nonlinearity "necessary, but not a sufficient criterion".
- Interpretation: behaviour comes from a deterministic but unstable, nonlinear initiator plus noise. Variability matters more in unconstrained behaviour (search, exploration, operant learning) and less in tightly constrained behaviour (escape).
- Agent: drive behaviour initiation from a small recurrent dynamical system near instability, so that intrinsic activity produces behaviour, rather than from a fixed ε-greedy or Gaussian noise term. Test the agent's quiet-room output with the same statistics: ISI tail, DFA α ≠ 0.5, and S-map nonlinearity.

**Brembs 2011, "Towards a scientific concept of free will as a biological trait", Proc R Soc B 278:930–939 (excerpts only)** — [PMC3049057](https://pmc.ncbi.nlm.nih.gov/articles/PMC3049057)
- Animals must balance efficient, environment-controlled responses against endogenously generated variability. Predictability is not an evolutionarily stable strategy (predators and competitors exploit it). Brembs proposes the mechanisms of behavioural variability as the biological basis of free will and rejects both strict determinism and pure randomness.
- A later paper cites it for the point that unpredictability protects prey from predators — [Exp Brain Res 2013](https://link.springer.com/article/10.1007/s00221-013-3407-6)
- Agent: variability is a feature to keep. Measure it rather than tune it away, and do not reward-shape the agent toward a single optimal trajectory.

**Lévy foraging (Humphries, Sims and colleagues)** — [Humphries et al. 2010 Nature 465 via RePEc](https://ideas.repec.org/a/nat/nature/v465y2010i7301d10.1038_nature09116.html)
- The data set covered 14 species of marine predators (sharks, tuna, marlin, among others). Lévy-like movement appeared in sparse, less productive waters and Brownian movement in productive, prey-rich habitats. The pattern is context-dependent, not a fixed trait.
- **Contested:** Edwards et al. 2007 (Nature 449, "Revisiting Lévy flight search patterns of wandering albatrosses, bumblebees and deer") reanalysed earlier Lévy claims with maximum-likelihood methods. A 2012 PLoS ONE critique by Edwards et al. questioned the methods of two of Sims and Humphries' Nature papers. Sims and Humphries replied that the evidence for scale-invariant search keeps accumulating — [reply, arXiv 1210.2288](https://arxiv.org/pdf/1210.2288); [Edwards 2007 DOI](https://doi.org/10.1038/NATURE06518)
- Agent: let search statistics depend on context, from the agent's own resource density and internal deficit, so that heavy-tailed search can emerge when food is sparse. Do not hard-code a Lévy distribution.

**1/f (pink) noise in human behaviour (Gilden)** — [Gilden 2001 review PDF](https://home.cs.colorado.edu/~mozer/Teaching/syllabi/7782/readings/gilden%202001.pdf); secondary summary [PMC3201842](https://pmc.ncbi.nlm.nih.gov/articles/PMC3201842)
- Gilden, Thornton & Mallon (1995, Science) first reported pink noise in trial-to-trial variability when people repeatedly estimated fixed time intervals. Pink noise means a log-log spectral slope near −1; white noise is near 0 and Brownian noise is −2. The same pattern was later found in reaction time, lexical decision and mental rotation series.
- **Contested:** the origin and meaning of 1/f in cognition are debated. No standard cognitive model predicts it, so calling the correlations "1/f" is vulnerable (per the secondary source above).
- Agent: log long series of the agent's reaction latencies or action choices and compute the spectral slope. Lifelike variability should land between white and Brownian, not at 0, which is what i.i.d. noise injection gives.

**Faisal, Selen & Wolpert 2008, "Noise in the nervous system", Nat Rev Neurosci 9:292–303 (excerpts)** — [PMC2631351](https://pmc.ncbi.nlm.nih.gov/articles/PMC2631351)
- Noise is present at every level from molecules to behaviour and contributes to trial-to-trial variability.
- Channel noise from voltage-gated ion channels limits neuronal reliability and cell size, and produces millisecond jitter in action-potential initiation and propagation.
- Box 1 covers the benefits of noise: a weak sub-threshold signal can cross threshold only with added noise (stochastic resonance). The review treats noise mainly as a problem the brain manages, through averaging, prior knowledge and redundancy.
- Agent: two sources of variability are biologically real and should coexist: true noise (cheap, local, in the units) and deterministic-chaotic intrinsic dynamics. Only the second carries the long-range structure seen in Maye 2007.

### Inferences
- Maye 2007 shows that the fly's variability is neither a fixed random number generator nor pure determinism. A simple way to get lifelike variability without scripting it is a recurrent core kept near instability, perhaps through homeostatic regulation of its own gain, with small intrinsic noise.
- Lévy and 1/f statistics are diagnostics, not design targets. Hand-coding them would be the kind of scripted "puppet show" the project forbids. They can serve as observe-only markers of lifelikeness.

### Gaps
- Exact per-group Lévy exponents and DFA α values in Maye 2007 are given only in figures. The second part of the paper (characters after 100k) was not read.
- The exact spectral slopes from the Gilden 1995 primary paper were not retrieved.
- The detailed conclusions of Edwards 2007 were not retrieved, only the citation and the dispute.

## 2. Critical brain dynamics: avalanches, dynamic range, and the critics

### Takeaway
Cortical tissue produces "neuronal avalanches" with power-law sizes (exponent about −3/2) and a branching ratio near 1. Near that critical point, dynamic range and information transmission are greatest. The claim that the brain is critical is contested: power laws can arise without criticality, and subsampling and time binning distort exponents. The safer reading is "near-critical / reverberating" dynamics.

### Cited Findings
- **Beggs & Plenz 2003 (J Neurosci 23:11167):** multielectrode recordings of rat cortex slices and cultures showed avalanche sizes following a power law with exponent −3/2 and a branching parameter close to the critical value of 1, as predicted for a critical branching process. Durations follow a different slope (about −2), and the results depend on the time bin — [review PMC3749752](https://pmc.ncbi.nlm.nih.gov/articles/PMC3749752); [PMC6741045](https://pmc.ncbi.nlm.nih.gov/articles/PMC6741045)
- **Shew, Yang, Petermann, Roy & Plenz 2009 (J Neurosci):** in cortical slice cultures, networks producing avalanches had maximal dynamic range, the ability to respond to the widest range of stimulus intensities. Shifting them away from criticality pharmacologically reduced it. This gave the first experimental support for the theory — [PMC search result](https://pmc.ncbi.nlm.nih.gov/articles/pmid/20007483)
- Near criticality, both dynamic range and the information that can be transmitted are maximised (review statement) — [PMC4068003](https://pmc.ncbi.nlm.nih.gov/articles/PMC4068003)
- **Critics (contested):** Touboul & Destexhe (2017) argued that power laws in avalanche sizes and durations can come from non-critical models. They proposed testing the exponent scaling relation instead, which non-critical models are not expected to satisfy — [Girardi-Schappo et al. 2020, Front Neural Circuits](https://www.doi.org/10.3389/FNCIR.2020.576727); [arXiv 2007.13813](https://arxiv.org/pdf/2007.13813)
- Priesemann's group showed that coarse sampling (LFP/EEG-like) can produce power laws even in non-critical systems, while spike recordings avoid this bias — [Pinheiro Neto, Spitzner & Priesemann, arXiv 1910.09984](https://arxiv.org/pdf/1910.09984)
- Subsampling plus time-bin choice is enough to shift apparent exponents away from those of the true critical point — [Girardi-Schappo et al. 2020](https://arxiv.org/pdf/2007.13813)

### Inferences
- What the criticality idea predicts for flexibility: one network sits between dead (sub-critical: inputs die out, behaviour rigid) and epileptic (super-critical: activity explodes). It then responds to small and large inputs alike and produces a broad, scale-free repertoire of internal events. That is a natural engine for variable but not random behaviour, consistent with Maye's "unstable but structured" result.
- Agent: give the recurrent core a slow homeostatic rule that holds its branching ratio, or spectral radius, near 1. The ratio can be measured from the agent's own activity. Let neuromodulator-like signals (section 3) push it slightly sub- or super-critical. Measure dynamic range and avalanche statistics only as diagnostics, and do not claim "criticality" from a power law alone.

### Gaps
- Exact dynamic-range numbers from Shew 2009 (for example the fold change between drug conditions) were not retrieved.
- I did not verify the term "reverberating regime" (Wilting & Priesemann 2018/2019) in this session, although it is the usual name for the slightly sub-critical regime with branching ratio of about 0.98 that they report in vivo.

## 3. Neuromodulators as gain, precision and state controls

### Takeaway
Four ascending systems act as global knobs on how sharply the brain selects and how much it explores. Locus coeruleus noradrenaline (NE) works through tonic versus phasic modes. Acetylcholine (ACh) tracks expected uncertainty and NE tracks unexpected uncertainty. Tonic dopamine (DA) encodes average reward rate, which sets response vigour. Serotonin (5-HT) supports patience, scaled by the belief that reward will come. These are low-dimensional, slowly varying state variables that change the gain or temperature of the whole system. That is exactly what makes moods and "ambiguous" inner states without explicit symbolic emotions.

### Cited Findings
**Aston-Jones & Cohen 2005, adaptive gain theory (Annu Rev Neurosci 28:403–450)** — [review PDF](https://pages.ucsd.edu/~jpineda/COGS260/monoamines/LC-NE%20review.pdf); [Princeton record](https://collaborate.princeton.edu/en/publications/an-integrative-theory-of-locus-coeruleus-norepinephrine-function-/)
- LC neurons have two modes. Phasic mode: bursts follow the outcome of task-related decision processes, raising gain at the right moment and supporting exploitation of the current task. Tonic mode: when task utility wanes, high baseline firing without phasic bursts goes with disengagement from the current task and search for alternatives (exploration).
- Performance is best at moderate tonic levels with prominent phasic responses to goal-relevant stimuli. Low tonic means drowsy or inattentive; high tonic means distractible. This is an inverted-U, close to the Yerkes–Dodson curve.
- The orbitofrontal and anterior cingulate cortices, which evaluate reward and cost, are proposed to drive the LC mode switch. Pupil diameter serves as a later-adopted proxy (later literature: phasic = exploit, tonic = explore) — [PMC3403821](https://pmc.ncbi.nlm.nih.gov/articles/PMC3403821)
- Agent: a single scalar "arousal/gain" state that multiplies the sharpness (inverse temperature) of choice and of the recurrent core's gain. It rises tonically when recent wholeness gain per unit time drops (utility waning) and spikes phasically on decision-relevant events. Exploration then emerges from a falling utility trend rather than from a scripted exploration schedule.

**Yu & Dayan 2005, "Uncertainty, neuromodulation, and attention", Neuron 46:681–692** — [PDF](https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%208/Yu2005.pdf); [NIPS 2005 "Norepinephrine and neural interrupts"](https://proceedings.neurips.cc/paper/2005/hash/b2ea5e977c5fc1ccfa74171a9723dd61-Abstract.html)
- ACh signals expected uncertainty, the known unreliability of predictive cues within a context. It down-weights top-down priors relative to bottom-up input.
- NE signals unexpected uncertainty, a change of context that the current model did not predict. It acts as a "neural interrupt" that triggers model revision or a reset.
- The model is a generalised Posner / attention-shift task. Later models adopt the ACh = expected-uncertainty mapping — [Frontiers Comput Neurosci 2012](https://www.frontiersin.org/articles/10.3389/fncom.2012.00005/full)
- Agent: two separate learned uncertainty signals computed from the agent's own prediction errors. A running estimate of typical error lowers trust in the cue, the slow ACh-like signal. A surprise relative to that running estimate triggers a reset or raised learning rate, the fast NE-like signal. Both are derived quantities, not scripted emotions.

**Niv, Daw, Joel & Dayan 2007, "Tonic dopamine: opportunity costs and the control of response vigor", Psychopharmacology 191:507–520** — [PDF](https://nivlab.princeton.edu/wp-content/uploads/sites/938/2025/10/s00213-006-0502-4.pdf); [Springer](https://link.springer.com/content/pdf/10.1007%2Fs00213-006-0502-4.pdf)
- In free-operant tasks, the optimal latency of each action balances the cost of acting fast against the benefit of getting reward sooner.
- The long-run average reward rate is the opportunity cost of time. A higher average reward makes sloth more costly, so all actions speed up, including ones unrelated to the reward. The authors propose that tonic DA (putatively in the nucleus accumbens) reports this average rate. This accounts for the large effect of DA drugs on vigour, which earlier RL models ignored.
- Beierholm et al. 2013 tested the prediction in humans with DA and 5-HT manipulations (cited in search; details not retrieved).
- Agent: track a slow average of own wholeness gain per unit time and use it to set action tempo and urgency. A rich life yields a brisk agent and a poor life a slow, energy-saving one. That gives mood-like vigour states with no hand rule.

**Miyazaki, Miyazaki, Yamanaka, Tokuda, Tanaka & Doya 2018, Nat Commun 9:2048 (serotonin and patience)** — [PMC5984631](https://pmc.ncbi.nlm.nih.gov/articles/PMC5984631); [Springer](https://link.springer.com/10.1038/s41467-018-04496-y)
- Optogenetic activation of dorsal raphe 5-HT neurons in mice prolonged waiting in no-reward trials when food reward probability was 75%, but not at 50% or 25%.
- In a Bayesian model, 5-HT activation raises the prior probability, or subjective confidence, that reward will arrive. Serotonin is therefore not a fixed "patience" dial: its effect depends on context.
- A 2020 follow-up from the same group found the effect largest when both reward probability and timing uncertainty were high (search snippet only) — [PMC7695476](https://pmc.ncbi.nlm.nih.gov/articles/PMC7695476)
- Agent: a slow "confidence that waiting pays" variable, learned from how often waiting in similar states restored wholeness, that sets the agent's give-up time. Persistence then varies by state and history.

**Dayan & Huys on serotonin and mood**
- Not retrieved in this session (see Gaps).

**Arousal and the inverted-U (Yerkes–Dodson)**
- Within adaptive gain theory, performance is best at intermediate tonic LC activity: an inverted-U in tonic NE — [Aston-Jones & Cohen review](https://pages.ucsd.edu/~jpineda/COGS260/monoamines/LC-NE%20review.pdf)
- The original Yerkes–Dodson (1908) curve and its later generalisation are widely criticised as over-extended. That source was not retrieved here; treat the universal inverted-U as **contested**.

### Inferences
- The four systems together form a small set of slow global state variables: gain or temperature (NE tonic), interrupt or reset (NE phasic), cue-trust (ACh), vigour (tonic DA = average reward rate) and patience (5-HT = confidence of eventual reward). Each can be computed from the agent's own history of wholeness and prediction errors, so none needs to be scripted. Their slow drift and interaction would give the "ambiguous", mixed inner states asked for: the same stimulus gets different responses depending on state.
- Design caution: these must stay quantities with function (gain, rate, threshold), not labels such as "anxious" or "happy". That fits the project's rules: no symbols or menus for desires, and only wholeness as reward.

### Gaps
- Dayan & Huys (2008, PLoS Comput Biol, "Serotonin, inhibition, and negative mood") and Huys & Dayan on serotonin, aversive Pavlovian inhibition and mood were not retrieved in this session. Known only from background knowledge, unverified here: 5-HT is proposed to mediate behavioural inhibition in the face of predicted punishment, and loss of that inhibition is linked to negative-mood spirals.
- Primary data numbers for LC tonic/phasic firing rates (for example the Usher et al. 1999 Science monkey data) were not retrieved.
- Primary sources for Yerkes–Dodson criticism were not retrieved.
- Numbers from Beierholm 2013 were not retrieved.

## 4. Individuality from identical starts

### Takeaway
Animals with the same genes, raised in the same environment, still become stable and distinct individuals. Fly handedness is consistent over weeks (r = 0.57–0.81) but not heritable (h² ≈ 0). The amount of individual variation is itself under genetic and circuit control: silencing central-complex neurons increases it. Identical mice sharing one enriched enclosure drift apart in exploration over months, and the divergence tracks adult neurogenesis. Individuality is therefore partly built by each animal's own experience history (nonshared, self-generated environment) and partly by developmental noise.

### Cited Findings
**Buchanan, Kain & de Bivort 2015, PNAS, locomotor handedness (full text read)** — [PMC4450378](https://pmc.ncbi.nlm.nih.gov/articles/PMC4450378)
- Data: more than 25,000 individual flies and 16,000,000 turn choices in Y-mazes. Seven lines with hundreds of flies each. Flies making fewer than 50 turns were excluded.
- Measure: each fly's fraction of right turns. The population mean is about 50%, but individuals are strongly left- or right-biased. Variability is measured as the mean absolute deviation (MAD) of the bias.
- Stability: individual turn bias correlated from r = 0.81 (day 1 vs day 2) to r = 0.57 (day 1 vs day 28), all P < 0.0001, with 85–184 flies per time point.
- Not heritable: mean h² = −0.03 (SE 0.018). Mating two left-biased flies did not produce left-biased offspring.
- Present in every genotype tested, including lines inbred for 10 generations (two Canton-S lines and one CA line) plus w1118. Inbreeding did not reduce variability.
- The amount of variability differs between lines (for example CS vs w1118), which suggests genetic control of variability as a trait.
- Circuit control: silencing central-complex neurons (c465, R16D01, R73D06) with Shibire^ts increased variability. Three central-complex mutants also increased it. Mushroom-body silencing had no effect. The central complex therefore suppresses idiosyncrasy.
- Kain et al. 2012 (phototaxis), as cited in this paper: identically reared inbred flies show broad phototactic diversity, and the extent of that variation is controlled by serotonin.
- Agent: identical initial weights with different seeds should still yield stable, measurable "personalities" across a life, for example a turn bias or exploration bias that holds across days. Individuality should be measured as test-retest consistency of each agent's biases against the spread across agents. A dedicated regulatory module could control how much idiosyncrasy is expressed, like the central complex here.

**Freund et al. 2013, Science 340:756–759, "Emergence of individuality in genetically identical mice" (abstract-level)** — [PubMed 23661762](https://pubmed.ncbi.nlm.nih.gov/23661762/); [TU Dresden press](https://tu-dresden.de/tu-dresden/newsportal/news/hirnzellen?set_language=en)
- 40 inbred (genetically identical) female mice lived in one large enriched enclosure, a design modelled on human monozygotic twins reared together. RFID antennas recorded dense longitudinal position data.
- Exploratory activity diverged over time, so individual differences increased with age.
- Cumulative roaming entropy (how evenly and widely a mouse covered the territory) correlated positively with adult hippocampal neurogenesis across individuals.
- A later paper cites these stable individual trajectories as explaining about 22% of the variance in adult neurogenesis — [PMC5049654](https://pmc.ncbi.nlm.nih.gov/articles/PMC5049654)
- The authors conclude that factors unfolding during development, including the animal's own behaviour, contribute to individual differences in brain plasticity and behaviour, beyond genes and the shared environment.
- Agent: several identical agents in one shared world should diverge through their own action histories, with what each explores feeding back into what it learns. If identical seeds converge to identical behaviour, the agent lacks this lifelike feedback loop. Roaming entropy is a cheap metric that maps directly onto this work.

### Inferences
- Two mechanisms make individuals from identical starts: (a) developmental stochasticity, fixed early and stable (fly handedness: stable, non-heritable), and (b) self-amplifying experience loops (mice: exploring more leads to more plasticity and further divergence). An artificial agent can have both: random initialisation or noise during early growth, and experience-dependent plasticity that compounds.
- The serotonin control of phototaxis variability (Kain 2012) and the central-complex control of handedness variability show that variability is regulated, not merely tolerated.

### Gaps
- Freund 2013 numbers not retrieved (the full PDF returned 403): duration (reported in the literature as about 3 months; the bioRxiv follow-up used 15 weeks, so unconfirmed for 2013), r value of the roaming-entropy–neurogenesis correlation, and variance growth curve.
- Kain et al. 2012 (BMC Biology, phototactic personality) primary numbers not retrieved.
- Other isogenic-personality work (clonal fish such as Amazon mollies — Bierbach et al. 2017 — and clonal crayfish) not covered in this session.

## 5. Exploration and exploitation as variability (Wilson 2014; Daw 2006)

### Takeaway
Humans explore in two ways. Directed exploration adds an information bonus that favours uncertain options. Random exploration adds decision noise. Both increase when more future choices remain (longer horizon), so even the "noise" is strategically adjusted rather than fixed. Brain imaging separates exploratory choices (frontopolar cortex, intraparietal sulcus) from value-based exploitation (striatum, ventromedial PFC).

### Cited Findings
**Wilson, Geana, White, Ludvig & Cohen 2014, J Exp Psychol Gen 143:2074–2081** — [PMC5635655](https://pmc.ncbi.nlm.nih.gov/articles/PMC5635655); [Princeton record](https://collaborate.princeton.edu/en/publications/humans-use-directed-and-random-exploration-to-solve-the-explore-e/)
- "Horizon task": two-armed bandits, with games giving either 1 free choice (horizon 1) or 6 (horizon 6) after forced-choice sampling.
- With the longer horizon, participants were more information-seeking (directed exploration: they chose the less-known option more) and had higher decision noise (random exploration). Both strategies are used and both scale with how valuable information is.
- Follow-ups: the same pattern holds in the loss domain. Rats also show directed exploration but change it with horizon in the opposite direction to humans — [NSF PAR](https://par.nsf.gov/servlets/purl/10437388)
- Agent: let both an uncertainty bonus and the choice temperature depend on the agent's own expected remaining life or time in a state. Explore more when much life remains and wholeness is safe; exploit when deficit is acute. Do not use a fixed ε.

**Daw, O'Doherty, Dayan, Seymour & Dolan 2006, Nature 441:876–879** — [PMC2635947](https://pmc.ncbi.nlm.nih.gov/articles/PMC2635947); [PDF](https://courses.cs.duke.edu/spring07/cps296.3/DawDolan_Nature2006.pdf)
- 14 subjects played a four-armed "restless" bandit (payoffs drift) during fMRI.
- A softmax rule, where exploration probability depends on value differences, fit choices better than ε-greedy or an uncertainty-bonus model. In this task no clear directed (uncertainty-bonus) exploration was found. That contrasts with Wilson 2014 and is attributed to task design.
- Frontopolar cortex and intraparietal sulcus were more active on exploratory choices. Striatum and vmPFC tracked value-based exploitation, and medial OFC tracked the size of the obtained payoff.
- Agent: value-graded (softmax-like) randomness is a good default. Note that "random" exploration in humans is value-sensitive, since bad options are rarely chosen, unlike uniform ε noise.

### Inferences
- Linking sections 3 and 5: adaptive gain theory (tonic NE leads to exploration) gives a possible neural knob for random exploration, the softmax temperature. Frontopolar cortex sits upstream of directed exploration. In an agent, temperature = f(NE-like utility trend), and the information bonus = f(ACh/NE-like uncertainty estimates, remaining horizon). All of these come from the agent's own history, which fits the "wholeness-only reward" rule.
- Interpretive caution: the Daw 2006 statement that softmax fit best and directed exploration was absent comes from background knowledge of the paper; the excerpts retrieved here confirm only the softmax framing and the brain regions.

### Gaps
- Effect sizes from Wilson 2014 (information-bonus and noise parameters for horizon 1 vs 6) were not retrieved.
- Daw 2006 model-comparison numbers were not retrieved.
- The causal link between NE and random exploration in humans (for example Warren et al. 2017 with propranolol and similar studies) was not covered in this session.
