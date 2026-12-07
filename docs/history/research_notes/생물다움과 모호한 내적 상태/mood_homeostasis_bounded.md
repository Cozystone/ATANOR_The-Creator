# Mood and affect as slow internal variables, homeostatic RL, and bounded cognition (fatigue, breakdown)

Scope note: PMC/PNAS/eLife pages were blocked by bot checks in this session. Primary texts were read through Europe PMC full-text XML (Eldar et al. 2016, Eldar & Niv 2015, Keramati & Gutkin 2014, Blain & Rutledge 2020) and a hosted PDF of Rutledge et al. 2014, extracted locally. Kurzban 2013, Maier & Seligman 2016, Arnsten 2009, Shenhav 2013, Lieder & Griffiths 2020, Hagger 2016, Huys 2013, Sterling 2012, Barrett, Seth and Solms come from abstracts and search snippets only. Items marked **[not re-verified]** are standard citations that I could not open this session.

## Q1. Mood as momentum of prediction errors (Rutledge 2014; Eldar & Niv 2015; Eldar, Rutledge, Dolan & Niv 2016; Blain & Rutledge 2020)

### Takeaway
Momentary mood is well modelled as an exponentially decaying sum of recent reward prediction errors (RPEs) and expectations. In Rutledge 2014 the forgetting factor was γ ≈ 0.61 per trial, so events more than about 10 trials back are almost forgotten. Eldar & Niv add that mood feeds back into how rewards are perceived, with a bias f. When f > 1 this is a positive-feedback loop, and above about f ≥ 1.2 it oscillates in simulation. Eldar et al. 2016 argue the loop is adaptive when rewards are correlated across states or trend over time ("momentum").

### Cited Findings
- **Happiness equation:** Happiness_t = w0 + w1·Σ_j γ^(t−j)·CR_j + w2·Σ_j γ^(t−j)·EV_j + w3·Σ_j γ^(t−j)·RPE_j, with 0 ≤ γ ≤ 1. CR is a certain reward that was chosen. EV is the expected value of a chosen gamble, and RPE is that gamble's prediction error. — [Eldar et al. 2016, TiCS, Box 1 (Europe PMC full text)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4703769/fullTextXML); [Rutledge et al. 2014 PNAS](https://www.pnas.org/doi/10.1073/pnas.1407535111)
- **Rutledge 2014 numbers (fMRI experiment):**
  - n = 26, 150 trials, happiness asked "after every two to three choice trials".
  - All weights were positive on average (all t(25) > 4.6), and EV weights were lower than RPE weights (t(25) = 4.3, P < 0.001).
  - Forgetting factor γ = 0.61 ± 0.30 (mean ± SD); fit r² = 0.47 ± 0.21.
  - With γ = 0.61, a £1 win five trials ago has only 8% of the impact of a £1 win just now. At γ = 0.8 the figure is 33%, and at γ = 0.4 it is 1%. "Rewards received more than 10 trials ago have essentially no influence on current happiness."
  - Total earnings did not predict final happiness once the last 10 trials were accounted for (P = 0.81, r² = 0.003).
  - Source: [Rutledge, Skandali, Dayan & Dolan 2014, PNAS (PDF)](https://digitalwellbeing.org/wp-content/uploads/2014/08/PNAS-2014-Rutledge-1407535111.pdf)
- **Rutledge 2014 replications:**
  - Smartphone app: 18,420 anonymous unpaid participants gave over 200,000 happiness ratings. RPE weights were positive in all 92 data subsets.
  - Parameters from the fMRI experiment predicted happiness in the other experiments (median r² > 0.23).
  - Source: [same PDF](https://digitalwellbeing.org/wp-content/uploads/2014/08/PNAS-2014-Rutledge-1407535111.pdf)
- **Rutledge 2014 neural finding:** ventral striatum activity during the task events before a rating correlated with later happiness (P < 0.05, small-volume corrected). Striatal activity at the time of the rating itself did not (P = 0.97). — [same PDF](https://digitalwellbeing.org/wp-content/uploads/2014/08/PNAS-2014-Rutledge-1407535111.pdf)
- **Eldar & Niv 2015, Nature Communications:**
  - **Design:** three slot-machine games, then a wheel-of-fortune draw that won or lost $7, then a test game. Mood was rated on a −5 to +5 scale. n = 56 (behaviour plus fMRI), 25 of them in the striatal analyses.
  - **Model:** prediction errors are computed against *perceived* reward, which is scaled by mood. Mood tracks recent prediction errors with its own step size η_h and is squashed to [−1, 1] by a sigmoid.
    - f = 1 means no bias. f > 1 means positive feedback. 0 < f < 1 means negative feedback.
    - Simulations with η_v = η_h = 0.1 and r = 10 oscillate when f ≥ 1.2.
  - **Results:**
    - Mood bias correlated with Hypomanic Personality Scale scores, r = 0.30, P < 0.05, n = 56.
    - The striatal reward response showed an HPS × wheel-of-fortune interaction, F(1,21) = 10.1, P < 0.005.
    - The mood-driven prediction-error component correlated with striatal activity, r = 0.43, P < 0.05, in participants with f > 1.3.
    - The fMRI regressor used f = 2.1 (the mean among participants with f > 1).
  - A 2017 corrigendum exists.
  - Source: [Eldar & Niv 2015 (Europe PMC full text)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5338993/fullTextXML); [corrigendum PMC5216070](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMC5216070)
- **Momentum learning rule (Eldar et al. 2016, Box 2):**
  - Value update: v_{t+1} = v_t + η(r_t − v_t).
  - Momentum (mood): m_{t+1} = m_t + η'((r_t − v_t) − m_t).
  - Biased update: v_{t+1} = v_t + η(f·m_t + r_t − v_t).
  - The stated function is fast spreading of a global change (for example, a whole season getting richer) across states that are each learned slowly.
  - Source: [Eldar et al. 2016](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4703769/fullTextXML)
- **Predicted pathologies (Eldar et al. 2016):**
  - If the learning rate is lower for negative than positive surprises, expectations become over-optimistic, producing repeated disappointment and persistent low mood.
  - A strong f, or habituating learning that is weak relative to mood (η << η'), gives cycles "even if there are no changes in the actual distribution of outcomes" (bipolar-like).
  - Source: [Eldar et al. 2016](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4703769/fullTextXML)
- **Refinement (Blain & Rutledge 2020, eLife):**
  - n = 75 in stable and volatile bandits, with reward magnitudes made irrelevant to learning.
  - Happiness tracked *probability* prediction errors (the learning-relevant signal) better than RPEs: ΔBIC 399 (stable) and 240 (volatile).
  - Best-model PPE weights were 1.32 (stable) and 1.14 (volatile); mean r² was 0.58 and 0.62.
  - Learning rates were about 0.16 (stable) vs 0.47 (volatile). Losses weighed more than wins.
  - Source: [Blain & Rutledge 2020 (Europe PMC full text)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7755387/fullTextXML)
- **Related lines:**
  - A replicated decline in mood during rest and simple tasks ("mood drift"): Jangraw et al. 2023, Nature Human Behaviour.
  - Serotonin and mood: "A mechanistic account of serotonin's impact on mood", Nat Commun 2020.
  - Mood-biased reward integration in hypomania: bioRxiv 2024.
  - All three appear only as titles in the [Europe PMC search listing](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=AUTH:%22Rutledge%20RB%22%20AND%20happiness&format=json) **[contents not read]**.

### Inferences
- **For the artificial agent:**
  - A mood variable need not be scripted. It can be a slow leaky average of the agent's own prediction errors about wholeness or learning progress, with γ near 0.6 per event, or a time constant matched to its life scale.
  - Its only hand-chosen properties would be two rates (η' > η) and whether it feeds back into perceived value (f).
  - Eldar's f is a dial between adaptive momentum and oscillation or instability. f ≥ 1.2 with equal rates oscillates in simulation, which gives a natural "breakdown" regime that can be measured.
- Blain & Rutledge suggest the input should be prediction errors on what the agent is learning (learning-relevant PEs), not raw reward. This aligns with the "progress of learning" second bedrock.

### Gaps
- Fitted per-subject values of η_h and f in Eldar & Niv 2015 were only in equation images and tables I could not read. Only f = 2.1 (the regressor value) and the f ≥ 1.2 oscillation threshold are confirmed.
- Smartphone-study γ and weights for Rutledge 2014 are not in the main text (in the SI, Table S3).

## Q2. Core affect, constructed emotion, interoceptive inference, felt homeostatic error

### Takeaway
These frameworks share a claim: affect is the agent's estimate of its bodily (allostatic) state, organised along valence and arousal. Testable parts include interoceptive accuracy measures, the valence-arousal structure, and links between allostasis and prediction error. Claims that affect *is* consciousness, or is "felt free energy", are philosophical and not established.

### Cited Findings
- Seth & Friston 2016 propose that emotional experience and embodied selfhood come from top-down inference on the multimodal causes of interoceptive signals. They describe this as a generalisation of two-factor theories. — [Seth & Friston 2016, Phil Trans B (PMC5062097)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5062097)
- **Barrett's account:**
  - The brain runs a metabolic "budget" for the body (allostasis), whose currency is glucose, water, salt and so on. Interoception is the sensory consequence of that regulation. — [APS Observer feature](https://www.psychologicalscience.org/observer/interoception-how-we-understand-our-bodys-inner-sensations); [Barrett & Quigley summary via Sennesh et al. 2022, PMC9270659](https://pmc.ncbi.nlm.nih.gov/articles/PMC9270659)
  - The theory paper is "The theory of constructed emotion: an active inference account of interoception and categorization", SCAN 2017. **[not re-verified]**
- Sennesh, Barrett, Quigley et al. 2022 argue that allostasis requires a model of the changing internal sensory conditions (interoception) as performance feedback. — [PMC9270659](https://pmc.ncbi.nlm.nih.gov/articles/PMC9270659)
- **Solms & Friston:**
  - Solms & Friston 2018 (Journal of Consciousness Studies 25(5–6):202–238) argue that consciousness is fundamentally interoceptive and that affect is its elemental form, with free-energy minimisation as the function. — [UCL Discovery PDF](https://discovery-pp.ucl.ac.uk/10057681/1/Friston_Paper.pdf)
  - Solms 2019 places this "extended homeostasis" in the upper brainstem, with changes in expected uncertainty felt as pleasure or unpleasure. — [Frontiers in Psychology 2018/19](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2018.02714/full)
  - Solms explicitly argues that affect is *not* synonymous with interoceptive inference, which puts him in tension with Seth & Friston. — [Solms talk slides, Zenodo](https://zenodo.org/records/7267746/files/ActInf%20GuestStream_16_Mark_Solms.pdf)
- Russell's core affect is a two-dimensional state (pleasure–displeasure × activation–deactivation) that is always present and that underlies emotion episodes. Russell 2003, Psychological Review 110:145–172. **[not re-verified]**

### Inferences
- **For the artificial agent:** the wholeness signal already provides valence: wholeness, or its change, is pleasant or unpleasant. An arousal-like axis could come from the size of the agent's interoceptive prediction errors, or from the expected uncertainty about its insides. That would yield a two-axis "core affect" without labels.
- **What is testable:** whether the internal variable is predicted ahead (allostasis) or only reacted to, and whether it biases later choices.
- **What is philosophy:** whether the agent "feels" it.

### Gaps
- No quantitative parameters exist for constructed-emotion or Solms-style models. They are frameworks, not fitted models. I did not open Seth 2013 (TiCS) itself.

## Q3. Homeostatic RL (Keramati & Gutkin 2014) and allostasis (Sterling)

### Takeaway
Define drive as the distance of the internal state from its setpoint, and reward as the reduction in drive. Maximising discounted reward then provably equals minimising discounted deviation. Concavity of the reward function yields risk aversion, and learned cue-response yields anticipatory (allostatic) responding. Multiple needs interact through one shared drive.

### Cited Findings
- **Drive and reward:**
  - Drive: D(H_t) = (Σ_i |h*_i − h_i,t|^n)^(1/m), with n > m > 1 required for the behavioural phenomena.
  - Reward: r(H_t, K_t) = D(H_t) − D(H_t + K_t), where K_t is the outcome's effect on the internal state.
  - Behaviour uses a sensory estimate K̂_t (the orosensory approximation), so taste predicts the effect before it arrives.
  - Source: [Keramati & Gutkin 2014, eLife (Europe PMC full text)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4270100/fullTextXML)
- **Theorem:**
  - With γ < 1, the policy that maximises the sum of discounted rewards also minimises the sum of discounted deviations.
  - With γ = 1, value depends only on the start and end states (path-independent), so the agent is indifferent to dangerous paths. Discounting is therefore needed for stability.
  - Source: [same](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4270100/fullTextXML)
- **Behavioural properties derived:**
  - Reward rises with dose and with deprivation.
  - Reward is concave in outcome size, which gives risk aversion (certain over risky at equal mean).
  - Deviation in one need inhibits reward from others (competing needs). The extracted inequality's sign looked like a typo; the text describes inhibition.
  - Anticipatory responding: a learned cue-triggered tolerance response reduces ethanol hypothermia, and the cue alone causes overshoot.
  - Oral but not intragastric water reinforces responding, while satiation depends on total intake.
  - Source: [same](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4270100/fullTextXML)
- **Simulation numbers:**
  - Agents starting 30 units from the setpoint never went beyond about 40 units in one run. The maximum across 10^5 agents × 1,500 trials was 61.
  - One reported parameter set: α = 0.4, β = 0.05, γ = 0.9, n = 4.
  - The γ = 0, γ = 1 and m = n = 1 controls behave differently (supplement figures).
  - Source: [same](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4270100/fullTextXML)
- Sterling 2012 defines allostasis: efficient regulation anticipates needs and prepares to satisfy them before they arise. Reactive systems adapt only after an error has occurred, "but any mistake is potentially fatal." — [Sterling 2012, Physiol Behav (PubMed 21684297)](https://pubmed.ncbi.nlm.nih.gov/21684297/); quote via [PMC8493823](https://pmc.ncbi.nlm.nih.gov/articles/PMC8493823)

### Inferences
- **For the artificial agent:**
  - Its bedrock, wholeness = 1 − mean squared deficit, is K&G's drive with n = 2 and m = 1, up to a constant factor (the mean). Strictly, m = 1 lies outside K&G's stated n > m > 1 range. But with n = 2 the reward Δ = D(H) − D(H + K) is still concave in the outcome (∂²r/∂k² = −2/N < 0), so risk aversion and deprivation-scaled reward still follow.
  - So risk aversion and need prioritisation should emerge without scripting.
  - Using reward = Δwholeness with γ < 1 gives the K&G equivalence theorem.
  - Anticipation (allostasis) needs a learned predictor of K, the agent's own "taste" or forward model. Without one, it is purely reactive.
- Squared deficit makes the worst need dominate, which is a natural conflict-resolution rule between needs.

### Gaps
- I could not read K&G's later sections on hyperpalatable food, overeating and full parameter tables (supplementary source data). I did not open Sterling's full text.

## Q4. Bounded / resource-rational cognition: effort, fatigue, control, ego depletion

### Takeaway
Effort and fatigue are best treated as cost signals, not as running out of fuel. Kurzban: felt effort measures the opportunity cost of keeping computation on the current task. Shenhav: the dACC allocates control by its expected value minus cost. Lieder & Griffiths: behaviour is optimal given limited computation. The literal "resource depletion" (ego depletion) effect largely failed preregistered replication (d = 0.04), and this remains **contested**.

### Cited Findings
- **Kurzban, Duckworth, Kable & Myers 2013 (BBS 36(6):661–726):**
  - Subjective effort is the felt measurement of the cost, especially the opportunity cost, of continuing the task. Running computations forgoes "the next-best use to which these systems might be put."
  - The resulting cost-benefit computations reduce effort and performance. — [UPenn repository](https://repository.upenn.edu/psychology_papers/11); [PMC3856320](https://pmc.ncbi.nlm.nih.gov/articles/PMC3856320)
  - Commentary critiques:
    - Gendolla & Richter: the model holds only when task demand is unknown. — [UPenn entry](https://repository.upenn.edu/entities/publication/783dc3e3-5588-40ee-a2a8-122bf0b7cd21)
    - The model cannot explain why tasks feel harder with repetition, since marginal opportunity cost should not predictably rise over time. — [Duke commentary](https://dukespace.lib.duke.edu/server/api/core/bitstreams/3bf32356-0796-4f61-b35d-217547ec2a4d/content)
- **Shenhav, Botvinick & Cohen 2013 (Neuron 79:217–240):**
  - The dACC estimates the expected value of control (EVC): the net value of allocating control (expected payoff minus intrinsic cost of control). It decides whether to invest control, how much, and with which strategy.
  - Source: [PMC3767969](https://pmc.ncbi.nlm.nih.gov/articles/PMC3767969); [Shenhav et al. 2016 Nat Neurosci](https://static1.squarespace.com/static/56e19a6d04426223be32a8b9/t/57ea77e8ebbd1a1447566de9/1474983912961/Shenhav_et_al-2016-Nature_Neuroscience.pdf)
- **Lieder & Griffiths 2020 (BBS):**
  - Cognition is modelled as the optimal use of limited computational resources. This unifies rational analysis, heuristics and bounded optimality, and reconciles impressive skills with apparent irrationality. — [Lieder & Griffiths PDF](https://cocosci.princeton.edu/papers/liederresource.pdf)
  - Rahnev's critique: the framework is flexible enough that it cannot prove humans are rational, though it is still useful for modelling. — [Rahnev 2020 BBS](https://rahnevlab.gatech.edu/documents/papers/Rahnev(2020)BBS.pdf)
- **Ego depletion (contested):**
  - Registered Replication Report: 23 labs, N = 2,141, d = 0.04, 95% CI [−0.07, 0.15].
  - The earlier meta-analysis had d = 0.62 across 198 tests, but Carter et al. found substantial small-study bias in it.
  - Source: [Hagger, Chatzisarantis et al. 2016 PDF](https://nature.berkeley.edu/garbelottoat/wp-content/uploads/hagger-chatzisarantis-2016.pdf)
  - Dang argues the e-crossing manipulation was ineffective. A later multisite test (Vohs et al. 2021) was judged to show "no evidence for or against". — [PMC8134656](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8134656/)
- **Gigerenzer:** simple heuristics are ecologically rational (fast-and-frugal, less-is-more). **[not re-verified]**

### Inferences
- **For the artificial agent:**
  - "Fatigue" can emerge if acting or thinking carries a priced cost that is compared with a next-best alternative, such as rest or offline consolidation.
  - The comparison is the hand-chosen part. No depleting fuel tank should be scripted.
  - In an agent with nightly consolidation, the opportunity cost of staying awake can rise with the unconsolidated backlog. This fills the gap critics raised: why effort grows with time on task.
  - This is a design hypothesis, not a finding.
- A real physical-resource version (a battery or energy variable in wholeness) is legitimate. It corresponds to bodily fatigue, not to ego depletion.

### Gaps
- I did not obtain numeric EVC model parameters or Kurzban's formal equations (there are none in closed form, to my knowledge, and I could not verify this).

## Q5. Stress and breakdown: Yerkes-Dodson, Arnsten, learned helplessness, anhedonia in RL

### Takeaway
- **Inverted U:** too little or too much catecholamine impairs prefrontal working memory, and uncontrollable stress flips control from the PFC to the amygdala and habit systems (Arnsten).
- **Learned helplessness reversed:** passivity is the *default* response to prolonged aversive events. What is learned is *control*, which is detected by the vmPFC and inhibits the dorsal raphe nucleus (Maier & Seligman 2016).
- **Anhedonia in RL:** mainly lowered reward sensitivity, not learning rate (Huys 2013, partly contested).

### Cited Findings
- **Arnsten 2009, Nat Rev Neurosci 10:410–422:**
  - Even mild acute *uncontrollable* stress rapidly and dramatically impairs prefrontal cognitive abilities, and chronic stress retracts PFC dendrites while amygdala dendrites expand.
  - Either too little or too much noradrenaline or dopamine impairs PFC working memory (inverted U).
  - Mechanism: cAMP and Ca²⁺–PKC signalling opens K⁺ (HCN) channels, weakening network connectivity and persistent firing. The same signals strengthen amygdala function.
  - Source: [PubMed 19455173](https://pubmed.ncbi.nlm.nih.gov/19455173/); [PMC2907136](https://pmc.ncbi.nlm.nih.gov/articles/2907136/)
- **Maier & Seligman 2016, Psychol Rev:**
  - Passivity to shock "is not learned". It is the default, unlearned response to prolonged aversive events, mediated by serotonergic activity of the dorsal raphe nucleus, which inhibits escape.
  - The medial PFC detects control (a vmPFC–dorsomedial striatum circuit) and then inhibits the DRN.
  - Activating vmPFC during uncontrollable shock reproduces the protection of control.
  - Learning control changes the PFC's response to *future* adversity (lasting resilience).
  - Mostly rat studies from one group; implications for depression are speculative.
  - Source: [PMC4920136](https://pmc.ncbi.nlm.nih.gov/articles/PMC4920136); [Baratta et al. 2023, PMC10205144](https://pmc.ncbi.nlm.nih.gov/articles/PMC10205144); [APA Monitor 2009](https://www.apa.org/monitor/2009/10/helplessness.aspx)
- **Huys, Pizzagalli, Bogdan & Dayan 2013, Biol Mood Anxiety Disord:**
  - Bayesian meta-analysis of 6 datasets and 392 sessions using a probabilistic reward task with an asymmetric schedule.
  - Depression and anhedonia mainly lowered reward sensitivity ρ, not learning rate ε. Pramipexole (a D2 agonist) mainly affected ε, and stress affected both.
  - ρ sets the asymptote of learned value, while ε sets how fast it is reached.
  - The later literature is inconsistent on ρ versus ε.
  - Source: [PMC3701611](https://pmc.ncbi.nlm.nih.gov/articles/PMC3701611); [Cambridge core reader](https://www.cambridge.org/core/product/F1867D29C1AD0DCEAAF31AAE47859D3C/core-reader)
- **Yerkes & Dodson 1908:** an inverted-U relation between arousal (originally shock strength in mice) and learning, with the optimum shifting lower for harder tasks. Later reviews argue the "law" is over-generalised. **[not re-verified; search returned nothing on Teigen's critique]**

### Inferences
- **For the artificial agent:**
  - Breakdown can be *grown*, not scripted. If a slow stress-like variable (sustained large wholeness deficit plus low controllability) shifts the agent's arbitration toward cheap habit or default policies, then under prolonged uncontrollable deficit it will act inefficiently. That is the biologically realistic failure.
  - The helplessness reversal implies the default should be passivity or conservation under prolonged harm. The *learned* part is an estimate of controllability (does my act change my wholeness?), which overrides the default.
  - This maps directly onto the existing "own effect" bedrock: controllability = imagined vs do-nothing effect on wholeness.
  - Anhedonia then appears as reduced effective reward sensitivity, a gain on Δwholeness. It can be measured as a fitted ρ from the agent's own choices, separately from its learning rate.

### Gaps
- I found no source giving a quantitative inverted-U curve (dose-response numbers) for Arnsten's catecholamine work in the abstract-level material. I did not read the Yerkes-Dodson critiques. There is no RL model fitting a learned-helplessness controllability parameter in this session (for example Lieder et al. 2013 "learned helplessness and generalization", or Huys & Dayan 2009 "A Bayesian formulation of behavioral control"). Both are known to exist but were not verified here.
