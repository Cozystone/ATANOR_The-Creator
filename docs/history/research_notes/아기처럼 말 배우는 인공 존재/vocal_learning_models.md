# Computational models of vocal learning with physical/articulatory vocal tracts, and birdsong learning

Scope note: these notes favour approaches with no text transcripts and no pretrained ASR/TTS/LLM. Where the strongest published results do rely on a pretrained recogniser or self-supervised speech model, this is flagged as "uses pretrained perception" so the report writer can contrast. Several PDFs were read in full text (Krug et al. 2023 TASLP, Krug et al. Interspeech 2023, Xu et al. 2024 J. Phonetics, Lavechin & Hueber EMNLP 2025, Murakami et al. ICDL 2015); others only via abstracts/search snippets, as marked.

## 1. Classic neural/articulatory models: DIVA, GODIVA, Kröger's model, VocalTractLab (VTL) and what has been trained on it

### Takeaway
DIVA and Kröger's model show the canonical two-step recipe (random babbling tunes sensorimotor maps; auditory targets come from other speakers; imitation practice tunes feedforward commands), but they are given their targets and phoneme frames by the designer. VocalTractLab is the de facto physical 3D vocal tract for learning studies; with it, models have reached highly intelligible German phonemes (up to ~97% listener recognition) and English CVC words, but only with a pretrained phoneme recogniser as the "ear" and many synthesis trials.

### Cited Findings
- DIVA: mappings are tuned in a babbling phase in which semi-random articulator movements produce auditory and somatosensory feedback; paired motor/sensory signals tune projections from sensory error maps to the feedback controller — [Guenther lab, DIVA page](https://sites.bu.edu/guentherlab/research-projects/the-diva-model-of-speech-motor-control/); [Guenther & Vladusich 2012](https://sites.bu.edu/guentherlab/files/2016/12/Guenther_Vladusich_2012_J-of-Neruolinguistics.pdf)
- DIVA's auditory targets are not discovered by the model; they are "initially tuned based on sample speech sounds from other speakers" / learned through exposure to the native language; feedforward commands are then tuned during attempts to imitate the target — [Guenther & Vladusich 2012](https://sites.bu.edu/guentherlab/files/2016/12/Guenther_Vladusich_2012_J-of-Neruolinguistics.pdf); [DIVA review, J. Child Language 2023](https://doi.org/10.1017/S0305000923000260)
- In a DIVA simulation, feedforward commands were poor at first and by about the 9th attempt feedforward control took over from feedback control (snippet-level; full context not read) — [Guenther & Vladusich 2012](https://sites.bu.edu/guentherlab/files/2016/12/Guenther_Vladusich_2012_J-of-Neruolinguistics.pdf)
- GODIVA extends DIVA to sequences, implementing chunking of frequently produced phoneme sequences (no further detail retrieved) — [DIVA review, J. Child Language 2023](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/CDB04B7A7319CB60CD757292AF5D94ED/S0305000923000260a.pdf/neurocomputational-modeling-of-speech-motor-development.pdf)
- Kröger's neural model: instances were trained "as in early stages of speech acquisition (babbling and imitation)" to create 20 virtual toddlers; categorical perception arises during babbling, while the vowel perceptual-magnet effect appears later during language-specific imitation training — [Kröger et al. 2007 ICPhS](https://tu-dresden.de/ing/elektrotechnik/ias/stks/ressourcen/dateien/forschung/publikationen/kroeger-2007-icphs.pdf?lang=en)
- Kröger's model organises syllables in a phonetic feature map shaped by babbling and imitation phases — [Kröger et al. 2019, Frontiers in Psychology](https://www.frontiersin.org/articles/10.3389/fpsyg.2019.01462/pdf)
- VTL motor control: VTL's own synthesis uses motor-state presets per phoneme, found from MRI and hand fine-tuned; "creation of such presets is very costly and time-consuming" and new speakers/languages need new measurements — [Krug et al., Interspeech 2023](https://discovery.ucl.ac.uk/10178237/1/krug23_interspeech.pdf)
- Krug, Birkholz et al. (IEEE/ACM TASLP 2023), "Artificial vocal learning guided by phoneme recognition and visual information": VTL as forward model; objective = cross-entropy between a pretrained phoneme recogniser's output (5 Bi-GRU layers × 256, 37 German phoneme classes, trained on KIEL + BITS corpora) and the intended phoneme. Learned 8 tense German vowels and 18 consonants (in /Ca/ context), 26 phonemes total; 100 runs per phoneme, each stopped after 1,000 synthesis steps — [Krug et al. 2023 TASLP](https://discovery.ucl.ac.uk/10168267/1/Xu_Krug_etA_IEEE2023_accepted.pdf)
- Same paper, results: human listener recognition of best (manually selected) learned stimuli = 96.9 ± 5.0% (audio-only) and 94.2 ± 7.6% (with visual lip/jaw loss), vs 87.7 ± 7.6% for VTL's hand-made presets; best-loss automatic picks 75.0% / 83.9%. Visual loss (lip/jaw from video) did not raise intelligibility but acted as regulariser toward biologically plausible articulations — [Krug et al. 2023 TASLP](https://discovery.ucl.ac.uk/10168267/1/Xu_Krug_etA_IEEE2023_accepted.pdf)
- Same paper, stalls: consonants learned only before /a/; syllables often sounded like clusters (/fa/→/fRa/, /Sa/→/Sga/) because a single-phoneme recogniser does not penalise CV transition artifacts; quality bounded by recogniser quality (problem for low-resource languages) — [Krug et al. 2023 TASLP](https://discovery.ucl.ac.uk/10168267/1/Xu_Krug_etA_IEEE2023_accepted.pdf)
- Xu, van Niekerk, Gerazov, Krug, Birkholz, Prom-on, Halliday & Xu (J. Phonetics 2024): VTL with an adult vocal tract and 1-year-old and 3-year-old child tracts learned 17 English target words (CVC minimal pairs like bead/bid/bed/bad/god/good plus body/buddy/Debbie/daddy) by stochastic (simulated-annealing-like) exploration, 10 parallel processes × 2k iterations in the first stage then refinement; feedback either raw acoustic features (MFCC/log-mel) or a trained speech recogniser — [Xu et al. 2024](https://discovery.ucl.ac.uk/10192527/1/Xu_1-s2.0-S0095447024000445-main.pdf)
- Same paper, numbers: adult model's recogniser-trained words reached 88% mean phoneme accuracy in open dictation by 173-recruited native US listeners (vs 95% for natural speech); recogniser-guided words were more intelligible than acoustic-feature-guided words; human accuracy correlated with recogniser error but not with acoustic error; 1-year-old model 56% onset / 32% vowel accuracy, 3-year-old 63% / 38%; learned parameters generalised to novel CVCV words — [Xu et al. 2024](https://discovery.ucl.ac.uk/10192527/1/Xu_1-s2.0-S0095447024000445-main.pdf)
- Same paper's claim about the field: "not a single study prior to the present one has successfully simulated the learning of intelligible words consisting of CVC syllables"; most prior vocal-learning models were restricted to vowels — [Xu et al. 2024](https://discovery.ucl.ac.uk/10192527/1/Xu_1-s2.0-S0095447024000445-main.pdf)
- Krug et al. (Interspeech 2023) "TensorTract": self-supervised control of VTL — Monte-Carlo-generated random pseudo-speech from VTL motor states linked to natural speech through a VQ-VAE latent (German MLS ~2,000 h plus BITS/KIEL). Inversion from natural speech: motor trajectories correlate r = 0.93 ± 0.09 with rule-based VTL trajectories, but trajectories are non-smooth and VTL produces artifacts; WER of the VTL re-synthesis of inverted speech 0.56 (male) / 0.52 (female) vs 0.04 for natural speech (ASR-judged) — [Krug et al., Interspeech 2023](https://discovery.ucl.ac.uk/10178237/1/krug23_interspeech.pdf)
- Krug & Birkholz copy synthesis with VTL + conv-recurrent nets: recognition rates (Google Speech-to-Text) of 73.88% German, 52.92% English, 52.41% Mandarin; an earlier LSTM version only 17.24% word accuracy (supervised on VTL-generated data) — [TU Dresden record](https://fis.tu-dresden.de/portal/en/publications/articulatory-copy-synthesis-based-on-the-speech-synthesizer-vocaltractlab-and-convolutional-recurrent-neural-networks(582a3537-03ec-4a50-9175-5af6411b73e2).html); [LSTM version](https://fis.tu-dresden.de/portal/en/publications/articulatory-copy-synthesis-using-longshort-term-memory-networks(b185112e-812c-40de-89c8-047ceea2d765).html)
- PAULE (Sering, Tübingen dissertation 2023): plans VTL's 30 control parameters for single German words from target acoustics or a semantic vector by minimising prediction error; uses no symbolic units (no motor primitives, targets or gestural scores); cannot synthesise whole sentences and has no somatosensory feedback — [Tübingen repository](https://publikationen.uni-tuebingen.de/xmlui/handle/10900/148802); [GitHub quantling/paule](https://github.com/quantling/paule/)

### Inferences
- The decisive variable for intelligibility in VTL studies is the "ear" (the perceptual objective), not the vocal tract: the same VTL learned intelligible words when guided by a category-level recogniser, but raw acoustic distance gave worse words and did not track human judgment (Xu et al. 2024; Krug et al. 2023). For a being without pretrained ASR, the ear must itself develop speaker-invariant categories from lived listening first.
- Practical ceiling to date with a physical tract: dozens of phonemes and ~17 short words, isolated, judged by listeners; no fluent sentences from a learned (not rule-based) controller.
- Counts of "trials" are in the thousands per syllable (1,000 synthesis steps × 100 runs per phoneme; 10 × 2k iterations per word) — orders of magnitude more than an infant's practice per word, so a being living at human tempo cannot afford pure black-box search per word.

### Gaps
- GODIVA's sequence-learning results and DIVA's exact babbling trial counts were not retrieved.
- Kröger et al. 2009 exact syllable inventory and training counts not found.
- PAULE quantitative results (word intelligibility) not retrieved.

## 2. Elija (Howard & Messum) and caregiver reformulation

### Takeaway
Elija learned to pronounce first words not by matching its sounds to adult sounds, but by having caregivers reformulate (imitate back) its own babbles, which lets it link its own motor patterns to adult L1 sounds without solving the acoustic correspondence problem itself; it was run with English, French and German caregivers.

### Cited Findings
- Howard & Messum 2011 (Motor Control 15:85–117): Elija progresses from babbling to learning names of objects, demonstrating that a non-imitative mechanism can drive learning to pronounce — [PEARL Plymouth record](https://pearl.plymouth.ac.uk/secam-research/674); [PMC 4204867](https://pmc.ncbi.nlm.nih.gov/articles/PMC4204867)
- Howard & Messum 2014 (PLoS ONE 9(10), "Learning to pronounce first words in three languages"): native speakers of English, French and German played caregiver; caregivers' responses to Elija were "almost always a reformulation of Elija's utterance into well-formed sounds of L1"; caregivers could then teach Elija to pronounce simple words via his serial imitation of the words' component sounds — [DOAJ / PLoS ONE record](https://doaj.org/article/114f6d6b638c40e1b41bfb393d4096eb); [PEARL](https://pearl.plymouth.ac.uk/secam-research/679)
- Messum & Howard argue imitation does happen, but usually the caregiver imitates the child, not the child the caregiver — [Messum & Howard 2015, J. Phonetics](https://pearl.plymouth.ac.uk/bitstream/handle/10026.1/4088/MessumHowardJofP2015.pdf;sequence=1)
- Related UCL system KLAIR: an infant-like talking head with an articulatory synthesiser that senses its virtual body; relies on caregiver reformulation to reinforce sounds — [Huckvale et al. Interspeech 2009](https://www.phon.ucl.ac.uk/home/mark/papers/is2009-klair-dist.pdf); [Xu et al. 2024 review](https://discovery.ucl.ac.uk/10192527/1/Xu_1-s2.0-S0095447024000445-main.pdf)

### Inferences
- Reformulation turns the hardest problem (my small tract vs adult big tract) into an associative one: the adult's echo is a label for what the infant just did. This maps naturally to a being with its own voice and a human partner who echoes it.
- The cost: it needs a responsive human partner many times; Elija is a model of a social loop, not of solitary learning.

### Gaps
- PMC full text was blocked by a browser check; exact numbers (how many motor patterns, how many words per language, listener ratings) for Elija were not retrieved. Report writer should not quote specific word counts.

## 3. Developmental-robotics models: goal babbling, curiosity, caregiver mirroring, visual help

### Takeaway
Curiosity (learning-progress) and goal babbling produce infant-like stage sequences and vowel/syllable repertoires in low-dimensional articulatory spaces; caregiver-imitation models reach ~70–80% vowel imitation accuracy after ~1,000 babble–response pairs; a purely auditory imitator can fail on lip-dependent vowels like [u] that vision solves.

### Cited Findings
- Moulin-Frier, Nguyen & Oudeyer 2014 (Frontiers in Psychology 4:1006): DIVA/Maeda articulatory synthesiser, 7 of 10 articulatory parameters + glottal pressure + voicing (no pitch); 18-D motor space (two commands per 800 ms vocalisation), 6-D auditory space (intensity, F1, F2 in two windows); agent picks auditory goals maximising competence progress; 9 simulations × 240,000 vocalisations — [PMC3893575](https://pmc.ncbi.nlm.nih.gov/articles/PMC3893575/)
- Same: stages self-organise — first no phonation / unarticulated sounds (to ~30k vocalisations), then unarticulated (to ~150k), then articulated; a tendency, not invariant (articulated-late stage seen in 4 of 9 runs); learner shifts from self-exploration to imitating peers once imitation starts yielding learning progress, and its mature repertoire drifts toward each teacher's sounds — [PMC3893575](https://pmc.ncbi.nlm.nih.gov/articles/PMC3893575/)
- Same, stated limits: correspondence problem (child vs adult tract) not modelled (adult sounds directly imitable); adult responses not modelled; online GMM learning forgets (why runs capped at 240k); stage boundaries set by hand; no pitch, no touch — [PMC3893575](https://pmc.ncbi.nlm.nih.gov/articles/PMC3893575/)
- Forestier & Oudeyer 2017 extended this to curiosity-driven vocal exploration used to manipulate simulated social peers — [Oudeyer review, arXiv 1802.10546](https://arxiv.org/pdf/1802.10546); [Robotic models of early language review, arXiv 1903.10246](https://arxiv.org/pdf/1903.10246)
- Philippsen (Bielefeld): goal babbling with VTL learns vowels and syllables found in ambient speech in a low-dimensional embedding goal space; code public ("goalspeech", uses Kröger's syllable gesture files) — [Philippsen thesis record](https://pub.uni-bielefeld.de/record/2921296); [GitHub goalspeech](https://github.com/aphilippsen/goalspeech); [KI 2021 paper](https://link.springer.com/10.1007/s13218-021-00704-y)
- Philippsen et al. 2014 ICDL bases imitation on prior supervised articulatory-acoustic training (critique by Murakami et al.) — [Murakami et al. 2015](https://tu-dresden.de/ing/elektrotechnik/ias/stks/ressourcen/dateien/forschung/publikationen/murakami-2015-icdl.pdf?lang=en)
- Rasilo & Räsänen 2017 (Speech Communication 86:1–23), online vowel imitation: infant learns to match its productions to caregiver speech when the caregiver imitates its babbles, with cross-situational associative learning tolerant of ambiguous caregiver responses; after 1,000 babble–response pairs, 70–80% vowel imitation accuracy — [Aalto research portal](https://research.aalto.fi/fi/publications/an-online-model-for-vowel-imitation-learning/)
- Rasilo et al. 2013 (LeVI): infant and caregiver have different tract sizes; infant needs no initial mappings, vowel primitives or knowledge of caregiver categories — [Rasilo SPASR 2013](https://home.ttic.edu/~klivescu/SPASR2013/final_submissions/rasilo_SPASR2013.pdf)
- Asada lab: Yoshikawa et al. 2003 — caregiver parroting of a robot's random cooing helps it acquire Japanese vowels (real robot); Ishihara et al. 2009 (IEEE TAMD) — mutual imitation with "automirroring bias" (caregiver hears infant vowels as closer to own categories) plus "sensorimotor magnets"; simulations indicate the caregiver's bias guides vowel development — [Ishihara et al. 2009](https://www.ece.uvic.ca/~bctill/papers/ememcog/Ishihara_etal_2009.pdf); [Yoshikawa LUCS](https://www.lucs.lu.se/fileadmin/user_upload/project/lucs/LUCS-pub/LUCS-101/Yoshikawa.pdf); [Ishihara et al. 2011, Cognitive Studies](https://www.jstage.jst.go.jp/article/jcss/18/2/18_2_361/_article/-char/en)
- Murakami, Kröger, Birkholz & Triesch 2015 ICDL "Seeing [u] aids vocal learning": two stages modelled on zebra-finch song learning (sensory learning of the ambient vowels in a reservoir network, then RL imitation in VTL, starting from schwa). With lips/jaw given by vision (13-D motor space) all target vowels [a] [i] [u] were imitated; with all degrees of freedom by audio alone, [u] was not learned in 10 days of simulation vs 10–20 minutes for the other vowels; the reward landscape is nearly flat in lip protrusion — [Murakami et al. 2015](https://tu-dresden.de/ing/elektrotechnik/ias/stks/ressourcen/dateien/forschung/publikationen/murakami-2015-icdl.pdf?lang=en)
- Murakami et al. side-stepped speaker normalisation by including the infant's own prototype vowels in auditory training, which they call "somewhat unrealistic" — [Murakami et al. 2015](https://tu-dresden.de/ing/elektrotechnik/ias/stks/ressourcen/dateien/forschung/publikationen/murakami-2015-icdl.pdf?lang=en)
- Warlaumont et al.: a self-organising map controlling muscles of a speech synthesiser, with reinforcement by salience (intrinsic) or by a caregiver who judges/imitates vowel-like sounds — [Xu et al. 2024 review](https://discovery.ucl.ac.uk/10192527/1/Xu_1-s2.0-S0095447024000445-main.pdf); [Lavechin & Hueber 2025](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1217.pdf); [Warlaumont, Westermann & Oller 2011](https://eprints.lancs.ac.uk/62387/1/WarlaumontWestermannOller2011.pdf)

### Inferences
- The developmental literature converges on three forces that work together: intrinsic exploration (curiosity / learning progress), a perceptual target store formed by listening first, and a social mirror (caregiver echoes / reformulates). Each alone stalls: curiosity alone gives vowel-like stages but not words; listening + RL stalls on hidden articulations ([u]); social mirroring needs many partner turns.
- Seeing the partner's mouth is a cheap, high-value extra channel (Murakami; Krug's visual regulariser).

### Gaps
- Philippsen's quantitative results (how many syllables, accuracy) not retrieved.
- No numbers retrieved for Asada-lab vowel accuracy.

## 4. Recent (2020–2026) deep / RL articulatory imitation from raw audio

### Takeaway
Without text, the best physical/articulatory imitation results are still at the vowel / single-word / short-utterance level; whole-utterance imitation from raw audio is achievable mainly when the "ear" is a pretrained self-supervised model (wav2vec 2.0) or recogniser, and learned trajectories are often non-human-like or noisy.

### Cited Findings
- Shitov et al. 2023 (Sensors 23(7):3437): model-based deep RL controlling VTL's 23 continuous parameters, 40 ms control steps; 5 cardinal vowels → 25 vowel-to-vowel transitions, 1,000 synthetic references; 15,000 learning iterations, ~5 h per run on one Quadro P6000 GPU; acoustic-only policy reached DTW/correlation close to the reference benchmark (CC_mfcc 0.88 vs 0.89) but was least stable, never converged without early stopping, and failed with MFCC instead of a learned acoustic word embedding; references were synthetic, not human — [PMC10147087](https://pmc.ncbi.nlm.nih.gov/articles/PMC10147087/)
- Georges, Lavechin, Schwartz & Hueber 2024 (Computational Linguistics 50(4)): self-supervised vocal-imitation agent with articulatory synthesiser, learned forward and inverse models, two inductive biases, VQ-VAE discretisation; most productions intelligible per perceptual tests, but articulatory trajectories inconsistent and only partially reproduce human acoustic–articulatory complementarity — [ACL Anthology 2024.cl-4.5](https://aclanthology.org/2024.cl-4.5)
- Lavechin & Hueber critique Georges et al.: trained on hyper-articulated single-speaker speech and failed to learn human-like trajectories — [Lavechin & Hueber, EMNLP 2025](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1217.pdf)
- Lavechin & Hueber 2025 (EMNLP): inverse model trained to minimise distance between input and imitated speech in a feature space; synthesiser is a neural articulatory synthesiser trained on EMA data (not a physical tract). With MFCC features, single speaker: place-of-articulation ABX 74%; multi-speaker: 56% (below MFCC acoustic baseline 62%). With pretrained wav2vec 2.0 middle layers: articulatory correlation with EMA ~0.51 (+38% over MFCC), ABX up to 77–80%, imitated speech WER down to 15% (Whisper-judged) at layer 7. Best layers balance phonetic discriminability with speaker invariance — [Lavechin & Hueber 2025](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1217.pdf)
- Same paper's limitations: fixed (non-growing) vocal tract; no babbling/exploration phase; clean data; suggests vision as anchor in noise — [Lavechin & Hueber 2025](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1217.pdf)
- Pink Trombone (lightweight browser vocal tract) has been matched to vocalisations by gradient descent (Südholt et al. 2023) and by neural regression (Cámara et al. 2024); no RL-on-Pink-Trombone paper found — [arXiv 2307.04702](https://arxiv.org/abs/2307.04702v1); [arXiv 2406.14379](https://arxiv.org/html/2406.14379v1)
- Krug et al. TensorTract (above) needs ~2,000 h of natural speech for its self-supervised latent and still produces noisy trajectories (VTL "does not simulate fast moving articulators very well") — [Krug et al., Interspeech 2023](https://discovery.ucl.ac.uk/10178237/1/krug23_interspeech.pdf)

### Inferences
- "Achievable without text" today: isolated vowels and vowel transitions (RL, ~10^4 iterations), single words with a learned planner (PAULE), short utterances only through a speaker-invariant learned ear. The speaker-normalisation (correspondence) problem is the recurring wall; solutions are (a) a categorical ear, (b) caregiver echoes, (c) seeing the face.
- An emergent-perception ear (self-organised from heard sound, not pretrained) is the missing piece for a text-free being; Lavechin & Hueber's MFCC multi-speaker failure (56% < 62%) quantifies the cost of a too-raw ear.

### Gaps
- Georges et al. 2024 numeric intelligibility scores not retrieved.
- Anastasopoulou and Sorensen work requested in the brief was not found in this pass.

## 5. Birdsong learning and parrot vocal mimicry

### Takeaway
Birdsong supplies the template: listen first and store a template, then practice with self-generated variability and an internal critic comparing own song to the template. Models of this learned real zebra-finch song with 90–96% accuracy in a few hundred trials. Social, contingent tutoring beats passive playback, though the live-vs-tape gap is partly confounded with multimodality. Parrots learned labels best via the model/rival method.

### Cited Findings
- Zebra finch two phases: sensory learning (stores father's song as auditory template), then sensorimotor learning (practice to match) — as summarised in [Murakami et al. 2015](https://tu-dresden.de/ing/elektrotechnik/ias/stks/ressourcen/dateien/forschung/publikationen/murakami-2015-icdl.pdf?lang=en)
- Doya & Sejnowski (NIPS 1994/1995): anterior forebrain pathway supplies synaptic perturbations and adaptive evaluation; RL maps auditory representation to motor commands; reproduces real and artificial songs in a few hundred learning trials; zebra finch song replicated with 90% (and 96% in a second version) spectrographic accuracy — [NeurIPS abstract](https://papers.neurips.cc/paper_files/paper/1994/hash/0a113ef6b61820daa5611c870ed8d5ee-Abstract.html); [Paper PDF](https://proceedings.nips.cc/paper_files/paper/1994/file/0a113ef6b61820daa5611c870ed8d5ee-Paper.pdf)
- Fiete, Fee & Seung 2007 (J Neurophysiol 98:2038–2057): LMAN injects variability into RA; HVC→RA plasticity driven by HVC activity × LMAN perturbation × a reinforcement signal from an internal critic comparing song to a memorised tutor template; learns in reasonable time even with delayed, imprecise, binary reinforcement — [Princeton record](https://collaborate.princeton.edu/en/publications/model-of-birdsong-learning-based-on-gradient-estimation-by-dynami/)
- Later work notes such models treat LMAN as pure Poisson noise and assume reward arrives directly in RA; two-stage learning (fast AFP then slow transfer to motor pathway) studied further — [Teşileanu et al., arXiv 1608.08040](https://arxiv.org/pdf/1608.08040); [Weight transfer model 2024](https://www.biorxiv.org/content/10.1101/2024.12.30.628217.full.pdf)
- Live vs tape: zebra finches learn better from a live tutor than from passive playback, usually attributed to social interaction; but live vs tape also confounds multimodal vs unimodal exposure, contingency and variability; contingent visual stimulation tied to the tutee's own actions improved learning; specific social feedback cues enhance learning — [Varkevisser et al., Leiden](https://scholarlypublications.universiteitleiden.nl/access/item%3A3483926/download); [Animal Cognition 2021](https://link.springer.com/article/10.1007/s10071-021-01547-8); [Carouso-Peck & Goldstein 2020](https://babylab.cornell.edu/files/2022/01/Carouso-Peck-Anim-Behav-2020.pdf)
- Pepperberg's model/rival (M/R) method (adapted from Dietmar Todt): one human trains, a second human answers as "model" and competes as "rival" for the trainer's attention; roles swap so the bird sees the exchange is two-way; Alex learned labels for 50+ object types and identified colour, shape, number and material; Alex later acted as model/rival for another parrot — [Wikipedia: Irene Pepperberg](https://en.wikipedia.org/wiki/Irene_Pepperberg); [Wikipedia: Alex](https://en.Wikipedia.com/wiki/Alex_(parrot)); [NPR transcript](https://www.npr.org/transcripts/96897162)

### Inferences
- The birdsong decomposition (template from listening; variability generator; internal critic; slow consolidation) is a direct, text-free blueprint, and it learns in hundreds of trials rather than tens of thousands, because the target is one fixed song and the critic is template-matching.
- Social contingency, not just audio exposure, is what live tutoring adds; for a digital being, a partner that responds contingently to its sounds (cf. Elija, Asada) is the analogue.

### Gaps
- Primary Konishi template-theory papers and the tape-vs-live effect sizes were not retrieved.
- Pepperberg sources here are secondary (Wikipedia/NPR); primary M/R papers not retrieved.

## 6. Prosody, tone, emotion and speaker style learned without text

### Takeaway
Only thin evidence: Prom-on, Xu and Birkholz's target-approximation line learns pitch/tone targets and VTL articulatory targets from recordings by analysis-by-synthesis, and Xu et al. 2024 drove f0 with stochastically learned targets; no model found that learns intonation, emotion or speaker style from social interaction rather than from recordings.

### Cited Findings
- qTA model: tone and intonation as syllable-synchronised sequential approximation of pitch targets (slope m, height b, rate λ); parameters recoverable from natural speech with high accuracy by analysis-by-synthesis (PENTAtrainer) — [Prom-on, Xu & Thipakorn, JASA 2009](https://www.homepages.ucl.ac.uk/~uclyyix/yispapers/Prom-on_etAl_JASA2009.pdf); [PENTAtrainer manual](https://www.homepages.ucl.ac.uk/~uclyyix/PENTAtrainer/resources/PENTAtrainer_script_manual.pdf)
- Prom-on, Birkholz & Xu 2013 (Interspeech): speech acquisition as distal learning with MFCC input and VTL controlled by target-approximation models, iterative analysis-by-synthesis — [Prom-on et al. 2013](https://tu-dresden.de/ing/elektrotechnik/ias/juniorprofessur-fuer-kognitive-systeme/ressourcen/dateien/forschung/publikationen/promon-2013-interspeech.pdf)
- PENTA: prosody encodes several communicative functions in parallel, each with its own encoding scheme — [Xu et al., Toward invariant functional representations](https://discovery-pp.ucl.ac.uk/id/eprint/1408312/1/Xu_et_al._Toward_invariant_functional_representations_author_version.pdf)
- Xu et al. 2024 synthesised f0 contours with stochastically optimised pitch-target parameters (fit to natural utterances) so suprasegmentals also came from optimisation, noting monotone pitch harms segmental judgments — [Xu et al. 2024](https://discovery.ucl.ac.uk/10192527/1/Xu_1-s2.0-S0095447024000445-main.pdf)
- Moulin-Frier et al. 2014 excluded pitch from the model entirely — [PMC3893575](https://pmc.ncbi.nlm.nih.gov/articles/PMC3893575/)

### Inferences
- Natural prosody for a learned articulatory voice is the least-researched part; the target-approximation idea (a few pitch targets per syllable approached with a time constant) is a compact, learnable control space that fits a text-free being.

### Gaps
- No source found for learning emotion or speaker style from interaction with a physical vocal tract. Infant-directed speech's high pitch as an aid to matching is only mentioned as a proposal by Murakami et al. 2015.

## 7. Compute: cost of articulatory synthesis and learning

### Takeaway
No published real-time factor for VocalTractLab was found; reported learning budgets are thousands of synthesis calls per phoneme/word, 10–20 minutes per vowel by RL (days for hard ones), and ~5 GPU-hours per RL run for vowel transitions.

### Cited Findings
- VTL computes the tract cross-section by solving a linear system of 97 equations; the developers tested numerical methods and memory strategies to reduce computation time (timing figures not in excerpt) — [Marwitz et al. 2018 ESSV](https://vocaltractlab.de/publications/marwitz-2018-essv.pdf)
- Krug et al. 2023 TASLP limited vowel targets to 200 ms "to ensure computational efficiency"; 1,000 synthesis steps per run, 100 runs per phoneme — [Krug et al. 2023](https://discovery.ucl.ac.uk/10168267/1/Xu_Krug_etA_IEEE2023_accepted.pdf)
- Murakami et al.: 10–20 minutes to learn [a]/[i] by RL in VTL; [u] not learned in 10 days — [Murakami et al. 2015](https://tu-dresden.de/ing/elektrotechnik/ias/stks/ressourcen/dateien/forschung/publikationen/murakami-2015-icdl.pdf?lang=en)
- Shitov et al.: ~5 h per training run on one GPU for 15,000 iterations — [PMC10147087](https://pmc.ncbi.nlm.nih.gov/articles/PMC10147087/)
- Several groups replace the slow/non-differentiable synthesiser by a learned neural forward model (Krug's M2L, Georges' forward model, Shitov's model-based RL) — [Krug et al. Interspeech 2023](https://discovery.ucl.ac.uk/10178237/1/krug23_interspeech.pdf); [Lavechin & Hueber 2025](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1217.pdf); [PMC10147087](https://pmc.ncbi.nlm.nih.gov/articles/PMC10147087/)

### Inferences
- A being that babbles live at human tempo should hold a learned internal forward model (imagination of its own voice) and only call the physical synthesiser for actual utterances; this is what all recent efficient approaches do.

### Gaps
- No measured CPU real-time factor for VTL, Maeda/DIVA synthesiser, or Pink Trombone was found; benchmarking locally is the only reliable route.
