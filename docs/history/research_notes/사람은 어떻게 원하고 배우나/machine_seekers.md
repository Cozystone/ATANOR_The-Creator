# Machine seekers: agents that choose what to learn without a fixed task reward, and where they stalled

Scope note: compiled 2026-12-07 from web searches and paper pages (about 20 tool calls). Items marked "(from paper abstract/summary)" were checked only at abstract or search-snippet level, not in full tables. Pretrained / language-model use is stated for every system.

## 1. Learning progress / competence-based intrinsic motivation (IAC, SAGG-RIAC, IMGEP, MAGELLAN, autotelic review)

### Takeaway
Learning-progress (LP) drives work well in small, hand-framed spaces: they avoid both the trivially easy and the unlearnable, build developmental sequences that look like infant stages, and run on tiny hardware (Raspberry Pi). They stall because the goal space, the "regions" over which LP is measured, and the state representation are nearly always supplied by the designer; the only recent system that scales LP to a large open goal space (MAGELLAN, 2025) does it by putting an LLM inside the agent.

### Cited Findings
- IAC (Oudeyer, Kaplan & Hafner, IEEE Trans. Evolutionary Computation 11(2):265-286, 2007): an intrinsic motivation system "which pushes the robot towards situations in which it maximizes its learning progress"; tested on a simple simulated robot and then a physical robot (Sony AIBO, "Playground Experiment") discovering affordances of objects on an infant play mat and vocal interaction with an adult "teacher" robot. No pretrained models. — [Oudeyer et al. 2007 PDF](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/oudeyer.pdf); [EPFL record](https://infoscience.epfl.ch/record/115468?ln=en)
- The robot's trajectories showed developmental stages "sharing many properties with infant development," with a mix of regularities and diversity across runs (self-organised stages, not programmed). — [Oudeyer & Smith 2016 review](https://cogdev.sitehost.iu.edu/labwork/oudeyerSmithTopics16.pdf); [Computational theories of curiosity-driven learning](https://arxiv.org/pdf/1802.10546)
- SAGG-RIAC (Baranes & Oudeyer, Robotics and Autonomous Systems 61(1):49-73, 2013): goal babbling in task space with goals chosen by competence progress; tested on a highly redundant arm, a quadruped learning omnidirectional locomotion with motor primitives, and an arm with a fishing rod on a flexible wire. Task-space exploration was much faster than actuator-space exploration; on the quadruped SAGG-RIAC beat the three other methods already at 1,000 iterations and appeared to reach better asymptotic performance. No pretrained models; goal space (e.g. body position on the floor) hand-defined. — [arXiv 1301.4862](https://arxiv.org/pdf/1301.4862)
- IMGEP (Forestier, Portelas, Mollard & Oudeyer, JMLR 2022; arXiv 2017): agent self-generates goals across several modular goal spaces and picks the space by LP; tested in 2D simulation, Minecraft, and a real humanoid (Poppy Torso) setup with distractors, discovering tool use. The real-robot version explores goal spaces "with several hundred continuous dimensions" with distractors and "learns online and incrementally on a Raspberry Pi 3" with simple memory-based (nearest-neighbour) policies. Introduces a stepping-stone-preserving mutation operator. No pretrained models; goal spaces (object positions per object) are hand-engineered perceptual modules. — [arXiv 1708.02190](https://arxiv.org/abs/1708.02190v1); [JMLR version](https://pdf.arxiv.org/pdf/1708.02190)
- Distractor handling in IMGEP comes from LP itself: modules for uncontrollable/distractor objects show no progress and get chosen less. — [arXiv 1708.02190](https://ar5iv.labs.arxiv.org/html/1708.02190)
- Colas, Karch, Sigaud & Oudeyer, "Autotelic agents with intrinsically motivated goal-conditioned RL" (JAIR 74:1159-1199, 2022) lists the open problems: most work assumes "pre-existing goal embeddings or reward functions"; goals usually come from a "pre-defined bounded space" or "hand-define a large combinatorial goal space," which "falls short of solving the intrinsically motivated skills acquisition problem"; goal generators are "bound to sample goals within the distribution of known effects," which "drastically limits exploration"; intermediate-difficulty goal selection is "sensitive to the presence of stochasticity"; "designing evaluation protocols is not trivial"; social interaction is usually modelled as direct teaching, "depriving agents of all autonomy." The survey does not treat scale or real-world deployment in depth. — [arXiv 2012.09830](https://ar5iv.labs.arxiv.org/html/2012.09830); [JAIR](https://jair.org/index.php/jair/article/view/13554)
- MAGELLAN (Gaven, Carta, Colas, Oudeyer et al., ICML 2025): the agent's LLM predicts its own past and current competence per goal, computes absolute LP, and samples goals proportionally (bandit with annealed epsilon-greedy). Because the LLM embeds goals semantically, competence on one goal generalises to unseen related goals. In the text environment Little-Zoo it is reported to be the only method letting the agent master all goal categories (>90% success) in a large, evolving goal space. Uses a pretrained LLM as both policy and LP predictor; text-only world. — [arXiv 2502.07709](https://arxiv.org/abs/2502.07709); [PMLR v267](https://proceedings.mlr.press/v267/gaven25a.html)

### Inferences
- The recurring pattern: LP works whenever someone has already cut the world into regions/goal spaces whose competence can be measured. Who cuts the world is the unsolved part; MAGELLAN outsources it to an LLM's semantic space, which a no-LLM being cannot do.
- The IMGEP Raspberry-Pi result is the strongest evidence that an LP drive itself is cheap enough for a small device; cost lives in perception/representation, not in the drive.
- "Absolute" LP (counting drops as progress too) is the standard way to fold forgetting into the drive (also in Matiisen, section 3).

### Gaps
- Exact quantitative numbers for the 2007 AIBO experiment and SAGG-RIAC error curves were not extracted (full PDFs not read).
- No source found of an LP-driven robot running continuously for weeks/months; reported runs are hours to a few days of interaction.

## 2. Curiosity in deep RL: ICM, RND, noisy TV, episodic curiosity, disagreement, Plan2Explore

### Takeaway
Prediction-error curiosity produces surprisingly game-competent behaviour in simulators with huge parallel compute, but it is attracted to noise ("noisy TV"/"couch potato"), aligns with goals only where human-designed games happen to reward novelty, and has rarely been shown on real robots beyond short manipulation demos. Fixes (random-target distillation, episodic reachability, ensemble disagreement, planning in a world model) each patch one failure mode.

### Cited Findings
- Burda et al., "Large-Scale Study of Curiosity-Driven Learning" (ICLR 2019): 54 environments (48 Atari, Super Mario Bros., 2 Roboschool, two-player Pong, 2 Unity mazes), no extrinsic reward; 128 parallel environments by default, 2048 for the large Mario run. Curious agents beat a random agent in 70-75% of Atari games; with 2048 envs the Mario agent discovered 11 levels, secret rooms and bosses. Random features often sufficed; learned inverse-dynamics features generalised better to new Mario levels (1-1 to 1-3; random features failed when the palette changed day->night). No pretrained models. — [ar5iv 1808.04355](https://ar5iv.labs.arxiv.org/html/1808.04355)
- Same paper, failure modes: in the Unity maze, adding a TV whose channel changes on an action "slows learning drastically" (only some agents eventually converge); prediction-error curiosity can fail in stochastic environments and also where unpredictability comes from model limits or partial observability. Curious agents did worse than random in some games (Atlantis, IceHockey); in Pong the agent maximised ball bounces rather than score. Agents avoid death only because death resets them to a well-predicted start, i.e. alignment with game goals is partly an artefact of game design. — [ar5iv 1808.04355](https://ar5iv.labs.arxiv.org/html/1808.04355)
- RND (Burda et al., ICLR 2019): novelty = error predicting a fixed random network's output, which removes the stochastic-target part of the noisy-TV problem for deterministic-observation noise. First method above average human on Montezuma's Revenge without demonstrations or state access, "occasionally completes the first level"; with no extrinsic reward it consistently finds more than half of the 24 rooms. No pretrained models. — [arXiv 1810.12894](https://arxiv.org/abs/1810.12894); [OpenAI blog](https://openai.com/index/reinforcement-learning-with-prediction-based-rewards)
- ICM (Pathak et al., ICML 2017) is the dynamics-prediction curiosity the large-scale study builds on (forward-model error in a feature space trained by an inverse-dynamics model). — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363) (cited from the paper itself; details from the Burda study above)
- Episodic Curiosity through Reachability (Savinov et al., ICLR 2019): bonus given only when the current observation is more than k steps (predicted by a learned reachability network) from all observations in an episodic memory; explicitly targets the "couch-potato" failure where the agent "finds a way to instantly gratify itself by exploiting actions which lead to hardly predictable consequences." Outperformed ICM in ViZDoom and DMLab navigation; a MuJoCo ant learned locomotion from first-person curiosity alone. No pretrained models. — [arXiv 1810.02274](https://arxiv.org/abs/1810.02274v5); [Google Research](https://research.google/pubs/episodic-curiosity-through-reachability/)
- Disagreement (Pathak, Gandhi & Gupta, ICML 2019): reward = variance across an ensemble of dynamics models; under pure noise all models converge to the same mean so disagreement does not stay high. Prior methods "get stuck in environments with stochastic dynamics or are too inefficient to be scalable to real robotics setups." Ran on a real 7-DOF Sawyer arm interacting with objects from scratch (example: a keybunch whose key poses are very hard to predict). No pretrained models. — [arXiv 1906.04161](https://arxiv.org/abs/1906.04161); [PMLR v97](https://proceedings.mlr.press/v97/pathak19a.html)
- Plan2Explore (Sekar, Rybkin, Daniilidis, Abbeel, Hafner, Pathak, ICML 2020): explores by planning in a learned latent world model toward expected future ensemble disagreement, then reuses the model for tasks given later. On 20 pixel-based control tasks without rewards it reached state-of-the-art zero-shot and adaptation performance, zero-shot "competitive to Dreamer" (a reward-supervised agent) on some tasks, few-shot matching or beating it. Simulation (DMControl) only; no pretrained models. — [arXiv 2005.05960](https://arxiv.org/abs/2005.05960); [PMLR v119](https://proceedings.mlr.press/v119/sekar20a.html)

### Inferences
- Each fix shifts the trap rather than removing it: RND removes target noise but remains drawn to anything novel in its random feature space; episodic reachability needs a memory and a learned distance; disagreement handles aleatoric noise but needs ensembles (memory/compute cost on a small device) and still rewards irreducible-but-model-limited regions.
- Learning progress (change in prediction error over time) is the principled noisy-TV fix: a TV shows high error but zero progress. This is the Oudeyer-line argument and matches the IMGEP distractor result above.
- Real-world curiosity evidence is thin: short single-arm manipulation sessions, not open-ended lives.

### Gaps
- Exact Plan2Explore per-task numbers and Disagreement robot success numbers were not extracted.
- No found study measuring noisy-TV robustness of these methods on a real robot over long periods.

## 3. Automatic curriculum learning (ACL), and what transfers to an agent choosing its own data

### Takeaway
ACL is the same idea as LP-driven exploration seen from the teacher's side: pick the training situations with the steepest (absolute) learning curve or highest estimated learning potential. It reliably speeds learning and improves generalisation in simulators, but always over a designer-given set of tasks/levels/parameters. For an agent choosing which videos to watch, the transferable pieces are: LP or regret per item/cluster, absolute slope to catch forgetting, and staleness to revisit.

### Cited Findings
- Portelas, Colas, Weng, Hofmann & Oudeyer, "Automatic Curriculum Learning for Deep RL: A Short Survey" (IJCAI 2020): ACL = mechanisms that "automatically adapt the distribution of training data by learning to adjust the selection of learning situations to the capabilities of DRL agents"; the literature "lacks theoretical foundations," so the survey is empirical. — [arXiv 2003.04664](https://ar5iv.labs.arxiv.org/html/2003.04664); [IJCAI](https://www.ijcai.org/proceedings/2020/671)
- Teacher-Student Curriculum Learning (Matiisen, Oliver, Cohen & Schulman, 2017): teacher picks subtasks with the steepest learning-curve slope and also tasks where performance is getting worse (addresses forgetting); solved a Minecraft maze "that could not be solved at all when training directly on solving the maze," an order of magnitude faster than uniform subtask sampling; matched or beat hand-crafted curricula on LSTM decimal addition and Minecraft navigation. Subtasks hand-defined; no pretrained models. — [arXiv 1707.00183](https://arxiv.org/abs/1707.00183v2)
- Kanitscheider et al. 2021 extended LP-based multi-task curricula to a visual, hard-exploration Minecraft domain (found, not read in detail). — [arXiv 2106.14876](https://ar5iv.labs.arxiv.org/html/2106.14876)
- Prioritized Level Replay (Jiang, Grefenstette & Rocktäschel, ICML 2021): replays training levels ranked by estimated future learning potential (TD-error based) plus staleness; improved sample efficiency and generalisation on Procgen (significant on 10 of 16 games) and MiniGrid; combined with the prior best method gave "over 76% improvement in test return" over standard RL. — [arXiv 2010.03934](https://ar5iv.labs.arxiv.org/html/2010.03934)
- PAIRED (Dennis et al. 2020) introduced Unsupervised Environment Design (a teacher generates levels by regret between two students); "Replay-Guided Adversarial Environment Design" (Jiang et al., NeurIPS 2021) recast PLR as UED, defined Dual Curriculum Design including both, and its PLR-perp variant did better on out-of-distribution zero-shot transfer and improved PAIRED. — [arXiv 2110.02439](https://ar5iv.labs.arxiv.org/html/2110.02439); [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/0e915db6326b6fb6a3c56546980a8c93-Abstract.html)

### Inferences
- For video choice: treat each video/cluster as a "level"; score = absolute change of own prediction error on it (TSCL/ALP), with a staleness term (PLR) so old material is revisited; pure-error scoring would pick static/noise videos (the noisy-TV analogue), while progress scoring would not.
- All ACL successes rely on a fixed, enumerable pool; open video streams require the agent to form its own clusters, which reconnects to the goal-representation gap in section 1.

### Gaps
- PAIRED's own numbers not retrieved; I found no ACL study where the "levels" are naturalistic videos chosen by an embodied agent without pretrained encoders.

## 4. Active information gathering and asking for help

### Takeaway
Embodied agents can learn when to ask, and modest help yields large gains, but only when asking is priced or budgeted; unpriced agents learn to ask at every step. Nearly all embodied help-seeking work uses language channels and often pretrained language/vision components.

### Cited Findings
- "Help, Anna!" (Nguyen & Daumé III, EMNLP 2019): photo-realistic simulator where an agent finding objects can request language-and-vision assistance; a learned policy decides when to request help; learning when to ask and how to interpret help "significantly boosted" performance, especially in unseen environments. — [ACL Anthology D19-1063](https://aclanthology.org/D19-1063/); [arXiv 1909.01871](https://arxiv.org/abs/1909.01871v1)
- Ask4Help (AI2 PRIOR): "asking for too much help can be costly, or annoying if the expert is a human being"; learns a policy for when asking is most effective; on object navigation an agent with 52% success rose to 86% using 13% help. — [AI2 Ask4Help](https://prior.allenai.org/projects/ask4help)
- HELP (Microsoft Research, imitation learning of assistance requests): without a budget the agent "will learn to ask for help at every step, which largely defeats the purpose." — [Microsoft Research](https://www.microsoft.com/en-us/research/?p=591421)

### Inferences
- The price of asking must be part of the agent's own value (as ATANOR's ask-priced result already does) rather than a hard cap; the literature mostly uses budgets/penalties chosen by designers.
- Asking is an information-gain action with a social cost; LP can value it (expected progress after the answer) without a language model, but I found no non-LLM, non-language implementation of that.

### Gaps
- No search budget left for information-gain question asking without LLMs (e.g., active learning with a human oracle in robots); this remains unverified here.

## 5. Lifelong / continual learning and open-endedness for a being that learns for years on one device

### Takeaway
Two separate failures threaten a years-long learner: catastrophic forgetting (old skills overwritten) and loss of plasticity (the network gradually stops learning new things at all). Open-endedness systems (POET and successors) show endless novelty is possible only inside a designed generator, and leading authors frame true open-endedness as unsolved.

### Cited Findings
- Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood & Sutton, "Loss of plasticity in deep continual learning" (Nature 632:768-774, 2024): standard deep-learning methods "gradually lose plasticity in continual-learning settings until they learn no better than a shallow network"; on a continual ImageNet binary-task sequence accuracy fell from 89% on early tasks to 77% (about linear-network level) by the 2000th task; shown in supervised and RL settings. Fix: continual backpropagation, which reinitialises a small fraction of less-used units; authors conclude sustained learning needs "a random, non-gradient component." — [Nature/PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/); [arXiv 2306.13812](https://ar5iv.labs.arxiv.org/html/2306.13812)
- EWC (Kirkpatrick et al., PNAS 2017) protects weights important to old tasks with a Fisher-information penalty; it is the standard consolidation baseline (cited from the paper; not re-checked in this session). — [arXiv 1612.00796](https://arxiv.org/abs/1612.00796)
- POET (Wang, Lehman, Clune & Stanley 2019) co-evolves environments and paired agents, aiming to evolve environments toward diversity and complexity while optimising agents; original version was a limited proof of concept on 2D obstacle courses. Enhanced POET (ICML 2020) used CPPN-encoded terrains, and introduced ANNECS as a metric of open-ended progress; called "the most open-ended algorithmic demonstration to date" by its authors. No pretrained models. — [Uber AI blog](https://www.uber.com/us/en/blog/poet-open-ended-deep-learning/); [Enhanced POET](https://www.uber.com/blog/research/enhanced-poet-open-ended-reinforcement-learning-through-unbounded-invention-of-learning-challenges-and-their-solutions); [arXiv 1901.01753](https://arxiv.org/abs/1901.01753v1)
- The POET authors presented such open-ended frameworks as possible stepping stones toward AI-generating algorithms (AI-GAs) "that could bootstrap themselves from simple beginnings to powerful problem solvers." — [Uber AI blog](https://www.uber.com/us/en/blog/poet-open-ended-deep-learning/)

### Inferences
- For a single bounded-memory device, rehearsal (replay of a fixed-size store) plus a plasticity-maintaining mechanism (unit reinitialisation) are the two evidenced levers; EWC-style penalties alone accumulate rigidity, which compounds plasticity loss.
- POET-style novelty lives in the environment generator's parameter space (terrain encodings); for a being in the real world the "generator" is reality, so the open problem becomes the being's own representation, again.

### Gaps
- Clune's AI-GA paper (arXiv 1905.10985) and Hughes et al. / Stanley-group "open-endedness is essential for artificial superhuman intelligence" (2024) were not retrieved this session, so their arguments are not cited here.
- No found demonstration of any deep-learning agent learning continuously for months on one consumer device.

## 6. Evolving rewards: optimal reward framework, evolved and meta-learned intrinsic rewards

### Takeaway
The optimal-reward line shows formally and empirically that a reward different from the fitness signal can make a bounded agent do better on fitness, and that such rewards can be searched by evolution or meta-gradients. Results come from small grid worlds, Atari and MuJoCo, with the outer loop needing many lifetimes; none grew broad knowledge.

### Cited Findings
- Singh, Lewis & Barto, "Where do rewards come from?" (CogSci 2009) and Singh, Lewis, Barto & Sorg, "Intrinsically motivated RL: an evolutionary perspective" (IEEE TAMD 2010): intrinsic rewards are primary, hard-wired from the start of life and then predicted by the value system; the question is where they come from, answered by optimising the reward function for fitness over a distribution of environments; builds on Ackley & Littman (1991) who evolved reward functions directly. — [Singh et al. 2009 (eScholarship)](https://escholarship.org/content/qt2v29r0b6/qt2v29r0b6.pdf?t=op2jv2); [Singh et al. 2010 TAMD PDF](https://web.eecs.umich.edu/~baveja/Papers/IMRLIEEETAMDFinal.pdf)
- Niekum, Barto & Spector, "Genetic programming for reward function search" (IEEE TAMD 2(2):83-90, 2010): genetic programming finds reward functions that let agents learn faster than with the natural task reward; especially useful for distributions of environments, nonstationary environments, and short agent lifetimes. — [GP bibliography](https://gpbib.cs.ucl.ac.uk/gp-html/Niekum_2010_ieeeTAMD.html); [AAAI 2010 abstract](https://ojs.aaai.org/index.php/AAAI/article/view/7772)
- LIRPG (Zheng, Oh & Singh, NeurIPS 2018): meta-gradient learning of an intrinsic reward alongside the policy, based on the optimal-reward framework; improved A2C on Atari and PPO on MuJoCo in most domains (reported: all 15 Atari games tried, 4 of 5 MuJoCo with delayed reward — from search summary, not re-checked in tables). — [arXiv 1804.06459](https://arxiv.org/pdf/1804.06459)
- "What can learned intrinsic rewards capture?" (Zheng, Oh, Hessel, Xu, Kroiss, van Hasselt, Silver & Singh, arXiv 1912.05500; ICML 2020 per common citation, venue not confirmed in this session): learns intrinsic rewards across multiple lifetimes; criticises LIRPG for being single-task, single-lifetime and myopic, so it cannot capture exploration across episodes or generalise to other agents. — [ar5iv 1912.05500](https://ar5iv.labs.arxiv.org/html/1912.05500)

### Inferences
- This line is the formal backing for "fix only an evolved bedrock, learn the rest": evolved rewards encode what helps a bounded learner across many lives, not the task answer. Cost: an outer loop of many lifetimes; on one PC this caps the bedrock to a few parameters (strengths), consistent with ATANOR's evolved-strength approach.

### Gaps
- Detailed numbers from Niekum 2010 and the 2020 meta-gradient paper were not extracted.

## 7. Honest assessment: why no system yet grows from such drives into broad real-world knowledge

### Takeaway
Across 15+ years the drives themselves work; what recurs as the bottleneck is (a) who defines the space over which novelty/progress is measured, (b) noise and uncontrollable regions, (c) compute and interaction scale versus slow real-world feedback, and (d) learning that cannot continue indefinitely (forgetting plus plasticity loss). Recent "open-ended" successes mostly import a pretrained LLM to supply (a).

### Cited Findings
- Goal spaces and representations are mostly hand-defined or bounded by already-seen effects (Colas et al. 2022). — [arXiv 2012.09830](https://ar5iv.labs.arxiv.org/html/2012.09830)
- Prediction-error curiosity is drawn to stochastic or model-limited regions; and its apparent competence in games partly reflects game design (Burda et al. 2019). — [ar5iv 1808.04355](https://ar5iv.labs.arxiv.org/html/1808.04355)
- Large simulated successes required 128-2048 parallel environments (Burda et al.), far beyond a single real body's sample rate. — [ar5iv 1808.04355](https://ar5iv.labs.arxiv.org/html/1808.04355)
- Earlier exploration methods were "too inefficient to be scalable to real robotics setups" (Pathak et al. 2019). — [arXiv 1906.04161](https://arxiv.org/abs/1906.04161)
- Deep nets lose plasticity under continual learning (Dohare et al. 2024). — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/)
- The scalable LP system of 2025 depends on an LLM for semantic goal generalisation (MAGELLAN). — [arXiv 2502.07709](https://arxiv.org/abs/2502.07709)
- Small-device, no-pretraining LP exploration is feasible (IMGEP on Raspberry Pi 3) but with hand-engineered object-position goal spaces. — [arXiv 1708.02190](https://arxiv.org/abs/1708.02190v1)

### Inferences
- Design implications for an embodied, no-LLM being driven by homeostasis + LP:
  1. Use progress, not error, for curiosity and video choice (noise-proof by construction), with absolute LP to catch forgetting and a staleness term to revisit.
  2. The make-or-break piece is the being's own grouping of experience into regions where progress is measured; this is exactly where every prior system either hand-coded or borrowed an LLM. Registering a diagnostic on "are the being's own regions stable and progress-separable?" is the cheapest early test.
  3. Homeostasis gives what pure curiosity lacked: a reason to avoid death and harmful noise that is not a game artefact (cf. Burda's "death = return to predictable start").
  4. Budget asking via the being's own value, since unpriced help-seeking collapses to asking always.
  5. Plan for plasticity maintenance (e.g., reinitialising low-use units) alongside bounded rehearsal, not just anti-forgetting.
  6. Expect slow real-world feedback: progress estimates need windows long enough to see change, otherwise LP is noise; simulators hid this by parallelism.
- Nothing found contradicts the claim that no system has yet grown from such drives into broad real-world knowledge; but absence of evidence here is from a limited search.

### Gaps
- Did not retrieve long-run real-robot curiosity studies (e.g., multi-day/weeks deployments) or surveys of developmental robotics' stalled promises (e.g., Lungarella et al. 2003, Cangelosi & Schlesinger 2015) in this session.
- Did not check post-2023 world-model explorers on real robots without pretrained vision.
