# How humans actively seek knowledge: children's and adults' self-directed learning (grounding for an artificial learner)

Scope note: findings below were checked against abstracts, PMC full texts or close secondary summaries found in this session (2026-12-07). Where a number came only from a secondary source it is marked. "Single study" = no replication located in this session (not necessarily unreplicated in the literature).

## 1. Active learning and self-directed exploration

### Takeaway
From 11 months, human learners do not sample the world uniformly: they spend exploration where their own predictions failed (Stahl & Feigenson 2015) or where evidence is ambiguous (Schulz & Bonawitz 2007; Cook, Goodman & Schulz 2011), and they design actions that test the specific kind of failure. Being taught narrows this exploration (Bonawitz et al. 2011): instruction buys efficiency at the cost of discovery.

### Cited Findings
- **Gureckis & Markant 2012** (Perspectives on Psychological Science 7(5):464–481) — review framing self-directed learning: learner control lets people concentrate effort on information they lack and reach information passive observation never provides; links it to machine-learning "active learning" (learner selects own training data); but people are not always optimal self-directed learners because of biases and heuristics. — [PubMed 26168504](https://pubmed.ncbi.nlm.nih.gov/26168504/); [APS release](https://www.psychologicalscience.org/news/releases/what-makes-self-directed-learning-effective.html)
- **Stahl & Feigenson 2015** (Science 348:91–94), 11-month-olds, N = 110 over 4 experiments. — [PMC5861377](https://pmc.ncbi.nlm.nih.gov/articles/PMC5861377)
  - Exp 1 (N = 40; solidity = ball passes through wall, continuity = object jumps between screens; n = 10/cell): looking time during events did NOT differ by outcome (F(1,36)=0.002, p=.96), yet learning of a taught hidden property (a sound) was better after violations: F(1,36)=10.69, p=.002, partial eta² = .23. Above chance after violations (solidity p=.01, continuity p=.005), not after consistent events.
  - Exp 2 control (novel sound at test): no "learning" — so Exp 1 is learning, not a visual preference (taught vs novel sound F(1,36)=5.35, p=.03, partial eta² = .13).
  - Exp 3 control: after a violation, teaching about a DIFFERENT new object gave no learning (p=.94) — the boost is specific to the object that broke the prediction.
  - Exp 4 (N = 40; solidity vs support violations): in 60 s free play infants preferred the violating object over a new distractor (F(1,36)=5.93, p=.02, partial eta² = .14); no preference after consistent events. Actions were hypothesis-specific: solidity violation → more banging, support violation → more dropping (event × outcome F(1,36)=9.43, p=.004, partial eta² = .21; dropping contrast only marginal, p=.056); no such pattern on the distractor (three-way interaction p=.032).
  - Caveat: n = 10 per cell; a large replication is not covered in this session (see Gaps).
- **Schulz & Bonawitz 2007** ("Serious fun", Developmental Psychology per secondary citation — final citation not confirmed in this session): preschoolers (mean 57 months) distinguish confounded from unconfounded evidence, preferentially explore the causally confounded toy rather than a novel toy (60 s free play), and spontaneously disambiguate the confounded variables in play. When evidence was unconfounded, novelty won. — [Schulz & Bonawitz preprint](https://cocosci.dreamhosters.com/Liz/SchulzBonawitzInPress.pdf)
- **Cook, Goodman & Schulz 2011** ("Where science starts", Cognition 120:341–349), 60 four- and five-year-olds, bead-activated music box. With unambiguous evidence children played indiscriminately and rarely isolated causes; with ambiguous evidence (some beads work, some don't) they both selected (Exp 1) and designed (Exp 2) informative interventions, e.g., snapping apart a bead pair to test each bead. Reported rates differ between summaries (one digest: 45% vs 5%; also "19 of 40") — verify in the paper. Overall variety of play was similar, so the difference is in the informativeness of actions, not in amount of play. — [Cook et al. PDF](https://web.stanford.edu/~ngoodman/papers/CookGoodmanSchulz2011.pdf); [BPS Research Digest](https://bps.org.uk/research-digest/pre-school-kids-reveal-their-instincts-science)
- **Bonawitz, Shafto, Gweon, Goodman, Spelke & Schulz 2011** ("The double-edged sword of pedagogy", Cognition 120:322–330), 85 preschoolers, Boston Museum of Science, toy with four hidden functions. Children explicitly taught one function ("pedagogical" condition) played for less time and found fewer other functions than children in accidental/interrupted/naive/baseline conditions. Exp 2: restriction also happened after overhearing instruction to another child, but not after watching instruction given to an adult or a non-pedagogical intentional action. Account: a helpful teacher would show all functions, so the learner rationally infers the shown set is exhaustive. — [PMC3369499](https://pmc.ncbi.nlm.nih.gov/articles/PMC3369499); [MIT News](https://news.mit.edu/2011/teaching-children-0630.html)

### Inferences
- Prediction error on a specific object should *gate* both what is learned and where the body goes next — not just raise generic attention. Stahl & Feigenson's controls show the boost is object-specific and does not come from longer looking.
- Exploration should be *hypothesis-shaped*: the kind of failed prediction should bias which motor test is chosen (bang vs drop). An artificial learner needs a link from "which expectation broke" to "which action would test it", rather than a single scalar novelty bonus.
- Ambiguity (several candidate causes fit the evidence) is a better exploration target than raw novelty; children choose the confounded familiar toy over a novel one.
- Being told can suppress exploration. For a companion that also receives instructions, testimony should not be treated as exhaustive by default, or its own discovery will shut off.

### Gaps
- Large-sample replications of Stahl & Feigenson 2015 (e.g., ManyBabies-style) were not located in this session; treat effect sizes from n = 10 cells as fragile.
- Exact final citation and numbers for Schulz & Bonawitz 2007 not confirmed from the published version.

## 2. Children's questions as information seeking

### Takeaway
Preschoolers ask questions at very high rates (about 76 information-seeking questions per hour in Chouinard's transcripts), the share of "why/how" questions grows from about 4% at age 2 to about 30% at 5, and children keep re-asking until they get a real explanation. Question efficiency (narrowing many possibilities with one question) improves with age and adapts to the problem from 7–11 years.

### Cited Findings
- **Chouinard 2007** (Monographs of the Society for Research in Child Development 72(1)), as described by Frazier et al. 2009: CHILDES transcripts of 4 preschoolers; most questions information-seeking, average 76/hour; explanation-seeking questions about 4% at 2;0–2;5 rising to about 30% at age 5; adults gave informative replies 64–79% of the time (78–86% in another study of the monograph); children repeated the same question much more after non-informative replies; at 1;0–1;5 explanation requests were about 3%. — [Frazier, Gelman & Wellman 2009, PMC2784636](https://pmc.ncbi.nlm.nih.gov/articles/PMC2784636)
  - Rate conflict: other papers cite "107 questions per hour" (likely all questions in conversation) vs 76/hour (information-seeking only). — [Kurkul & Corriveau 2017](https://www.bu.edu/learninglab/files/2017/02/Kurkul-Corriveau-2017.pdf); [Ruggeri et al.](https://cocosci.princeton.edu/papers/Ruggeri_DevPsych.pdf)
- **Frazier, Gelman & Wellman 2009** (Child Development): Study 1 = 6 CHILDES children aged 2–4, 3,162 causal why/how questions; Study 2 = 42 children aged about 3–5 (means 3;11 and 4;9), shown unusual items with scripted adult answers. After an explanation children asked a new follow-up question (18.5% / 21.4%) and rarely re-asked (9.4% / 1.2%); after a non-explanation they re-asked the same question (24.0% / 21.4%) and rarely followed up (4.6% / 6.6%). Read as evidence that "why" questions are real requests for causal explanation, not bids for attention. — [PMC2784636](https://pmc.ncbi.nlm.nih.gov/articles/PMC2784636)
- **Ruggeri & Lombrozo 2015** (Cognition 143:203–216), 287 children aged 7–11 plus adults, 20-questions-style tasks (Mosher & Hornsby 1966 coding: hypothesis-scanning "is it X?" vs constraint-seeking "is it an animal?"). Children adapted their question type to make search efficient when alternatives were equally likely (Study 1) and when the problem was hard (Studies 1–2). Younger children rely more on hypothesis-scanning; older children and adults more on constraint-seeking. — [Ruggeri & Lombrozo PDF (MPG)](https://pure.mpg.de/pubman/item/item_2214210_8/component/file_2603338/id10000510_PP.pdf)

### Inferences
- A question is an action whose payoff is an answer that removes uncertainty; the child judges the answer's quality (explanation vs non-answer) and keeps the question "open" until satisfied. For an artificial learner: keep an unresolved-question state that persists and is re-issued if the reply did not change its own predictions.
- Efficiency develops late (7–11+) and depends on the structure of the hypothesis space; early askers ask "is it X?" — a crude but workable start, so a learner can begin with point checks and grow toward splitting questions.
- Asking only pays if informants answer: adults give informative replies 2/3–4/5 of the time, so a learner must also handle non-answers.

### Gaps
- Chouinard's exact per-hour rate definitions (76 vs 107) not checked against the monograph itself.
- Did not obtain effect sizes for Ruggeri & Lombrozo's adaptation effect.

## 3. Selective trust, testimony and epistemic vigilance

### Takeaway
Children are by default credulous toward testimony (toddlers trust even surprising claims about the physical world, Jaswal 2010), but from about 4 years they track informant accuracy (Koenig & Harris 2005) and from about 4 understand deception and invert a liar's advice (Mascaro & Sperber 2009). Trust is weighed against confidence in one's own prior belief.

### Cited Findings
- **Koenig & Harris 2005** (Child Development 76(6):1261–1277), 3 experiments, N = 119 preschoolers. Two informants gave conflicting labels; in training one named familiar objects correctly, the other wrongly. 4-year-olds, but not 3-year-olds, chose above chance to accept new labels from the previously accurate speaker; children generally discriminate knowledgeable vs ignorant speakers more easily than accurate vs inaccurate. — [U. Minnesota record](https://experts.umn.edu/en/publications/preschoolers-mistrust-ignorant-and-inaccurate-speakers/); [Pasquini et al. 2007](https://www.bu.edu/learninglab/files/2012/05/Pasquini-et-al-2007.pdf)
- **Mascaro & Sperber 2009** (Cognition 112:367–380, "The moral, epistemic and mindreading components of children's vigilance towards deception"): 3-year-olds already prefer a benevolent over a malevolent communicator, but only at 4 do children understand the falsity of a lie; in a two-cup task with an informant described as a "big liar", 4-year-olds preferentially chose the cup NOT pointed at. Review: 3-year-olds over-extend trust to deceptive and mistaken informants; distrust of a misleading informant using ordinary communicative means appears at 4–5. — [Sperber site](https://www.dan.sperber.fr/?p=733); [Mascaro & Morin review (CORE)](https://core.ac.uk/download/210884903.pdf)
- **Jaswal 2010** (Cognitive Psychology 61(3):248–272), 4 studies with toddlers: robust bias to trust even surprising testimony that conflicts with expectations about the physical world (e.g., where a dropped ball landed), modulated by how confident the child is in its initial belief. — [PMC2930108](https://pmc.ncbi.nlm.nih.gov/articles/PMC2930108)
- **Seen vs told in search (Ganea & Harris 2010, as cited)**: told that an object moved, 23-month-olds failed to update and searched where they last saw it; 30-month-olds used the verbal information. — [Blake, Ganea & Harris 2012](https://bu.edu/cdl/files/2013/08/blake_ganea_harris_2012.pdf)
- **Bascandziev & Harris 2010** (Developmental Science, "Dealing with conflicting information: young children's reliance on what they see versus what they are told", as indexed; design not verified in this session): 4- and 5-year-olds relied on what they had seen and disregarded an adult's false testimony when retrieving a toy; a review cites the same authors for young children setting aside gravity-based expectations to search where an adult says. Mixed picture — direction depends on whether children saw the event themselves. — [PubMed 20121871](https://pubmed.ncbi.nlm.nih.gov/20121871/); [Lane et al. 2014](https://cdn.vanderbilt.edu/vu-my/wp-content/uploads/sites/2066/2019/04/14134251/Lane-et-al-More-than-Meets-the-Eye-2014.pdf)

### Inferences
- Trust should start high and be *earned down* per informant from that informant's track record against what the learner later checks itself — i.e., informant reliability is learned, not wired.
- Own direct perception tends to beat a contradicting claim when the learner actually saw the event (Bascandziev & Harris), while testimony wins about things the learner did not or cannot see (Jaswal; Ganea & Harris at 30 months). The weight of testimony should depend on the learner's own confidence in its prior.
- Deception understanding (inverting a known liar) arrives later than accuracy tracking; a companion meeting the open internet needs both, in that order.

### Gaps
- Harris & Koenig 2006 (Child Development, "Trust in testimony: how children learn about science and religion") was named in the brief but not retrieved in this session; no claims from it are included.
- Exact samples and effect sizes for Bascandziev & Harris 2010 and Mascaro & Sperber 2009 not verified from full text.

## 4. Integrating others' knowledge with own experience: source monitoring and metacognition

### Takeaway
Children often remember a fact but not how they learned it (source amnesia), with large gains in source monitoring between about 3 and 8 years. Uncertainty monitoring — lower confidence after wrong answers and opting out when unsure — is already present at 3 (Lyons & Ghetti), though its link to explicit confidence is contested.

### Cited Findings
- **Drummey & Newcombe 2002** (novel-fact source paradigm; secondary descriptions only): separates *source amnesia* (child attributes a learned fact to outside the experiment) from *source forgetting* (wrong source within the setting); source monitoring tied to frontal development; reviews place major improvement at 3–8 years. In related work, 4-year-olds were better at recalling "having been told" than "having seen". — [Thierry & Spence, J Cog Dev (UT Dallas)](https://labs.utdallas.edu/ilp/files/2020/12/JCogDevThierrySpence.pdf); [PMC3951329](https://pmc.ncbi.nlm.nih.gov/articles/PMC3951329)
- **Lyons & Ghetti 2011** (Child Development, "The development of uncertainty monitoring in early childhood") and **2013**: 3-, 4- and 5-year-olds chose among ambiguous drawings and rated confidence; at all ages confidence was lower after wrong choices; given a "don't want to pick" option, children opted out when unsure and so raised their accuracy. — [UC Davis release](https://www.ucdavis.edu/news/i-dont-want-pick-preschoolers-know-when-they-arent-sure-video); [Leckey et al. 2024](https://cogdevlab.uccs.edu/sites/default/files/inline-files/Child%20Development%20-%202024%20-%20Leckey%20-%20Toddlers%20%20visual%20exploration%20during%20decisions%20predicts%20uncertainty%20monitoring%201%20year.pdf)
  - Contested: Paulus et al. (3.5-year-olds) did not find the link between implicit uncertainty monitoring and explicit confidence judgments. — [PMC4627761](https://pmc.ncbi.nlm.nih.gov/articles/PMC4627761)

### Inferences
- Keep a source tag on every stored item (lived vs told, and by whom) — humans lose it easily in early childhood, which is exactly when they over-trust. Separating seen and told is a precondition for later re-weighting an informant once it proves unreliable.
- A usable "I don't know" signal (opt-out) appears early and directly improves accuracy; for an artificial learner this signal is also the trigger for asking or exploring (section 2).

### Gaps
- Johnson, Hashtroudi & Lindsay (1993) source-monitoring framework not retrieved; original Drummey & Newcombe 2002 numbers not checked.

## 5. Curriculum in the wild: self-generated input and learning progress

### Takeaway
Infants' own bodies and abilities create an ordered visual diet — faces dominate early, hands-with-objects later (Jayaraman, Fausey & Smith 2015; Fausey et al. 2016). Adults free to choose among tasks avoid tasks they have mastered and are best fit by models that follow learning progress (Ten et al. 2021). Gopnik argues childhood itself is a protected high-exploration phase.

### Cited Findings
- **Jayaraman, Fausey & Smith 2015** (PLoS ONE): head cameras, 22 infants aged 1–11 months, >72,000 infant-perspective scenes in daily life; faces are frequent early and the face input changes over the first year (parents not told faces were the focus). — [PMC4445910](https://pmc.ncbi.nlm.nih.gov/articles/PMC4445910)
- **Fausey, Jayaraman & Smith 2016** (Cognition 152:101–107): 34 infants, 1 month–2 years, 143 h of head-camera video sampled at 1/5 Hz. Earlier period dense in faces, later period dense in hands; hands mostly touching objects; shift tied to motor milestones. Related conference work: order faces → others' hands → own hands → touching → holding. — [PMC4856551](https://pmc.ncbi.nlm.nih.gov/articles/PMC4856551)
- **Jayaraman, Fausey & Smith 2017** (Developmental Psychology): face-input hypothesis supported with time sampling (84 infants, 3–24 months) and head cameras (36 infants, 1–24 months). — [UEA portal](https://research-portal.uea.ac.uk/en/publications/why-are-faces-denser-in-the-visual-experiences-of-younger-than-ol/)
- **Ten, Kaushik, Oudeyer & Gottlieb 2021** (Nature Communications 12:5972): in free exploration of several learning activities, people used competence information to avoid easy tasks, and models with a learning-progress component best fit task choice — first direct human evidence for the learning-progress hypothesis from developmental robotics. — [PMC8514490](https://pmc.ncbi.nlm.nih.gov/articles/PMC8514490)
- **Gopnik 2020** (Phil Trans R Soc B 375:20190502): childhood's distinctive cognitive traits (broad exploration in a protected period) trade off with adult exploitation; childhood is "evolution's way" of resolving explore–exploit, likened to simulated annealing (high temperature early, cooling later). Theoretical argument, not a single experiment. — [PMC7293160](https://pmc.ncbi.nlm.nih.gov/articles/PMC7293160); [APS column](https://www.psychologicalscience.org/observer/explore-exploit-solve)

### Inferences
- A curriculum need not be hand-designed: changes in the body (what it can reach, hold) reshape its own input stream. For an artificial learner, gating sensors or effectors by its own competence produces an ordered diet for free.
- Learning progress (change in own prediction error), not error itself, is the human-fit selection signal among activities; this also explains avoiding both mastered and hopeless tasks.
- A protected early phase with high exploration and low cost of error, followed by gradual "cooling", is the developmental template.

### Gaps
- Ten et al. 2021 is adult data; direct child evidence for learning-progress-based choice was not found in this session.
- No effect sizes retrieved for Ten et al.

## 6. Adults: curiosity, non-instrumental information and memory

### Takeaway
Information is valued like a reward: monkeys' dopamine neurons signal expected advance information even when it changes nothing about the outcome (Bromberg-Martin & Hikosaka 2009), humans pay scarce resources for trivia answers in proportion to curiosity, and curiosity states improve memory for the answer and for unrelated material encountered during the state (Kang et al. 2009; Gruber et al. 2014).

### Cited Findings
- **Bromberg-Martin & Hikosaka 2009** (Neuron 63:119–126): macaques choosing between cues for variable water reward preferred cues giving advance information about reward size, and preferred it sooner; information did not give extra water nor change trial completion (non-instrumental). 47 presumed midbrain dopamine neurons signaled both expected water and expected information, scaled with the animal's preference. — [PMC2723053](https://pmc.ncbi.nlm.nih.gov/articles/2723053); [ScienceDaily](https://sciencedaily.com/releases/2009/07/090715131433.htm)
- **Kang, Hsu, Krajbich, Loewenstein, McClure, Wang & Camerer 2009** (Psychological Science 20(8):963–973): trivia-question curiosity tracked caudate (anticipated reward) activity; more curious subjects spent more tokens or waiting time to get answers; curiosity raised memory-region activity after wrong guesses and predicted better recall of surprising answers 1–2 weeks later. fMRI sample reported as 19 undergraduates, 40 questions (secondary report). — [Berkeley abstract](https://neuroecon.berkeley.edu/papers/papers_files/Kang_PsychSci_2009.html); [PubMed 19619181](https://pubmed.ncbi.nlm.nih.gov/19619181/)
- **Gruber, Gelman & Ranganath 2014** (Neuron 84(2):486–496): N = 19 (secondary report), >100 trivia questions rated for curiosity; during the wait for the answer an unrelated face was shown for an incidental judgment. High curiosity improved memory for answers and for the incidental faces, at immediate and one-day delayed tests; anticipatory activity in midbrain and nucleus accumbens rose with curiosity; individual incidental-memory benefit tracked midbrain and hippocampus activity and their connectivity. — [PMC4252494](https://pmc.ncbi.nlm.nih.gov/articles/PMC4252494); [Scientific American](https://scientificamerican.com/article/curiosity-prepares-the-brain-for-better-learning/)
  - Small-sample fMRI; later PACE framework (Gruber & Ranganath 2019) builds on it. — [PMC6891259](https://pmc.ncbi.nlm.nih.gov/articles/PMC6891259)

### Inferences
- The same valuation system that scores food also scores information, so "wanting to know" can be grounded in the existing reward/bedrock system rather than added as a separate hand-made drive — though in these studies the information is about a reward, which is a narrower case than general curiosity.
- Curiosity is a state that widens the memory window: things met while curious are stored better even when unrelated. For an artificial learner, the anticipation period before an answer is a natural moment to raise write strength to memory.

### Gaps
- Effect sizes for Gruber et al. 2014 and Kang et al. 2009 not extracted; both are small-N fMRI and partly replicated in behavioural form only (not checked here).
- Child-specific neural data on curiosity-memory coupling not covered.
