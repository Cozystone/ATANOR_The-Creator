# Models that learn speech perception and grounded words from raw sensory streams (and developmental robotics / emergent communication)

Scope note: 18 tool calls were used. Primary texts were read in full for two items: Vong et al. 2024 (Science PDF) and Räsänen's 2026 review chapter (arXiv 2603.08359). For everything else only abstracts or search snippets were checked. Items not verified in this session are listed under Gaps, not as findings. "Text used?" and "pretrained?" are stated wherever the source says so.

## 1. Unsupervised early phonetic learning from raw speech (ZeroSpeech, DPGMM, CPC/STELA, Schatz 2021, Dupoux 2018)

### Takeaway
Self-supervised prediction on raw audio, with no text and no labels, reproduces several infant phonetic findings: native-language discrimination at about 50 hours, and native > non-native discrimination. But:
- The units it learns are not phoneme categories.
- Lexical knowledge stays weak even after about 3,200 hours.
- Results get much worse when the input is real child-centred home audio instead of audiobooks.

### Cited Findings
- **Dupoux 2018 (Cognition 173:43-59)** proposes "reverse engineering" infant language learning with AI. The roadmap asks for:
  - realistic input with little or no supervision, drawn from large ecological home recordings;
  - privacy-preserving repositories of home data;
  - psycholinguistic tests that humans and machines can both take.
  - [arXiv 1607.08723](https://arxiv.org/abs/1607.08723v3); [HAL](https://hal.archives-ouvertes.fr/hal-01888694)
- **ZeroSpeech 2015, Track 1 (subword units).** It evaluates learned speech features with the minimal-pair ABX discrimination task. The official topline was posteriorgrams from a supervised ASR system. — [Versteegh et al., Interspeech 2015](https://www.isca-archive.org/interspeech_2015/versteegh15_interspeech.html)
- **Chen et al. 2015, DPGMM.** A Dirichlet-process Gaussian mixture is fitted to raw acoustic frames with no labels. Its posteriorgrams:
  - clearly beat MFCCs on ABX error;
  - were comparable to posteriorgrams from phoneme recognisers trained on a different language;
  - the paper calls itself a "feasibility study".
  - [Chen et al., Interspeech 2015](https://www.isca-archive.org/interspeech_2015/chen15n_interspeech.html)
- **Schatz, Feldman, Goldwater, Cao & Dupoux 2021 (PNAS 118(7) e2001844118).**
  - Distributional learning on raw, unlabelled, realistic speech predicts the perception differences seen in American English and Japanese infants.
  - But the learned units are "too brief and too fine-grained" to be phonetic categories.
  - So infants may learn a speech-adapted perceptual space rather than discrete phoneme categories, which challenges the "phonetic category hypothesis".
  - [PNAS PDF](https://obj.umiacs.umd.edu/pnas-paper/e2001844118.full.pdf); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924220)
- **Original CPC and APC papers.**
  - They trained on fixed sets of 100 hours (CPC) and 360 hours (APC).
  - Phonetic knowledge was measured with a supervised linear probe on phone labels, so the evaluation was not label-free.
  - [Räsänen 2026 review, arXiv 2603.08359](https://arxiv.org/abs/2603.08359)
- **STELA (Lavechin et al. 2025).** Architecture:
  - a CPC encoder, then k-means into discrete tokens, then an LSTM that predicts the next token;
  - no text and no linguistic priors.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **STELA training data and tests.**
  - It was trained on 50 to 3,200 hours of English or French **audiobooks**, meant to simulate input up to about age 3 (citing Cristia 2023 and Coffey et al. 2024).
  - Lexical test: "spot-the-word", where the model should prefer real words over nonwords. The stimuli were synthesised with Google TTS.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **STELA results.**
  - Native ABX was about 75% after 50 hours and over 81% after 3,200 hours.
  - Native > non-native throughout, a native-language bias like infants'.
  - Unlike infants, non-native discrimination kept rising instead of declining.
  - The lexical score was only about 63% (chance is 50%) after 3,200 hours, "incomplete compared with learning in real infants".
  - Words with high lexical scores were the frequent words.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **STELA on real child-centred long-form home recordings (Lavechin et al. 2024).**
  - Learning was "considerably more challenging" than from audiobooks, and the native-language advantage did not appear.
  - Three inductive biases restored some, but not all, of it: speech/non-speech separation, speaker distinction, and data augmentation.
  - Typical speech-to-noise ratio in infants' input is about 0 to 10 dB.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Small-data and other results.**
  - APC and CPC learn phonemic knowledge from only a few hours of Mandarin and French (Cruz Blandón & Räsänen 2020).
  - Adding simulated prenatal (low-pass filtered) exposure did not generally improve the fit to infant data, but it changed the learning trajectories (Cruz Blandón et al. 2025).
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)

### Inferences
- Phonetic attunement looks learnable from raw audio at infant-scale amounts (tens to a few thousand hours).
- Word-form knowledge from audio alone is not: about 63% at a "3-year" data budget.
- The bottleneck in real homes is auditory scene analysis (noise, overlapping speakers), not the learning objective.

### Gaps
- The exact ZeroSpeech leaderboard numbers (ABX error per year 2015, 2017, 2019, 2020, 2021) were not retrieved.
- The DPGMM ranking in 2015 was not confirmed.
- The "language models from 60k hours" item is not identified. Possibly Libri-light (60k hours) as used by GSLM, Lakhotia et al. 2021, but that was not checked.
- Lavechin's own primary papers were not opened; their numbers above come via Räsänen's review.

## 2. Visually grounded speech without text (Harwath & Glass, VG-HuBERT, Räsänen & Khorrami, Nikolaus)

### Takeaway
Pairing raw speech with images makes word-like segments emerge inside models that never see text. But the image-caption corpora are adult descriptive speech at a scale of hundreds of hours. When naming events are cut to realistic rates, word learning works only if an audio-only phase comes first.

### Cited Findings
- **Peng & Harwath 2022 (Interspeech), VG-HuBERT.**
  - HuBERT or wav2vec 2.0 is trained to match spoken captions with natural images.
  - Word segmentation and clustering emerge in the CLS-token self-attention heads, and much less in base HuBERT or wav2vec 2.0.
  - On Buckeye segmentation and ZeroSpeech spoken-term discovery it is "on par with or better than" published methods.
  - Text and pretraining: no text, but it **starts from pretrained self-supervised speech models**.
  - [arXiv 2203.15081](https://arxiv.org/abs/2203.15081); [Interspeech PDF](https://www.isca-archive.org/interspeech_2022/peng22c_interspeech.pdf)
- **Follow-ups to VG-HuBERT.**
  - Syllable discovery inside VG-HuBERT by min-cut (2023).
  - PW-HuBERT, trained on pseudo-word targets from VG-HuBERT segmentations (2024).
  - [arXiv 2305.11435](https://arxiv.org/abs/2305.11435); [PW-HuBERT](https://par.nsf.gov/servlets/purl/10567308)
- **Data scale problem.**
  - Places Audio Captions (400k) and SPEECH-COCO each have hundreds of thousands of image/spoken-caption pairs, "hundreds of hours" of speech highly descriptive of the image.
  - Infants hear far fewer such references (Clerkin & Smith).
  - Most early visually grounded speech (VGS) studies used synthetic speech; Harwath et al. 2016 was an exception.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Khorrami & Räsänen 2021.**
  - In both CNN and RNN VGS models, phonemic, syllabic and lexical information emerge: phonemes in early layers, syllables in middle layers, words in deep layers.
  - This holds for synthetic and real speech.
  - It generalises to infant-directed speech (Brent corpus, not used in training).
  - Temporal segmentation is above chance, so no separate segmentation module is needed.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Khorrami et al. 2023: audio self-supervision plus VGS.**
  - Audio-only training gives no word-to-referent knowledge.
  - Audio-visual training after audio-only training speeds lexical learning, and referents emerge quickly.
  - Referential knowledge was robust to later audio-only training (no catastrophic forgetting).
  - The order was always the same: phonemes, then word forms, then word-referent links.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Khorrami & Räsänen 2025.**
  - SPEECH-COCO was resampled to empirical naming rates for 80 objects, simulating 2, 4 or 6 months of audio-visual input. A first audio-only phase stood in for months 0 to 6.
  - Lexicon growth was qualitatively infant-like from 6 to 12 months.
  - It **failed without the prior audio-only phase**.
  - Pretraining: the visual encoder was a pretrained self-supervised encoder, taken as a stand-in for infant visual learning.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Räsänen & Khorrami 2019, SEEDLingS infant headcam data.**
  - About 3.5 hours of grounded speech gave signs of emerging lexical and phonetic knowledge.
  - But "vision" was **manually annotated labels** of what the infant attended to, not pixels.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Other VGS results.**
  - Nikolaus et al. 2022: a VGS model on **Peppa Pig cartoons** learns word and utterance meaning despite referential ambiguity and audio-video asynchrony.
  - Kamper et al. 2019: 30,000 utterance-image pairs; the model's semantic-relatedness ratings matched human ratings.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Review verdict.**
  - "Modeling studies that simultaneously use real child-centered audio and visual input at a realistic scale are still missing."
  - All reviewed models learn passively from input "independent of the learner's actions".
  - They need multiple passes (epochs) over the data, which is implausible for infants.
  - [Räsänen 2026](https://arxiv.org/abs/2603.08359)

### Inferences
- A sound-before-meaning curriculum is not only a finding but a requirement under sparse naming: an audio-only phase was needed for word learning to work.
- That is directly relevant to an embodied learner that hears far more speech than it sees named.

### Gaps
- DAVEnet (Harwath, Torralba & Glass 2016/2018) recall@10 figures and hours of Places audio were not retrieved.
- Synnaeve/Dupoux visually grounded work was not checked.
- Nikolaus et al. numbers were not retrieved.

## 3. Learning from a child's view (Vong et al. 2024, Orhan & Lake, BabyView, SAYCam)

### Takeaway
CVCL learns real word-referent mappings from one child's headcam. But **its language input is manually transcribed text, not audio**, and its vision encoder was pretrained by self-supervision. It used about 1% of the child's waking hours and multiple training epochs.

### Cited Findings
- **Vong, Wang, Orhan & Lake 2024 (Science, doi 10.1126/science.adi1374).**
  - Data: SAYCam-S, one child aged 6 to 25 months.
  - 600,000 video frames paired with **37,500 transcribed utterances**, from 61 hours of video.
  - About 1% of waking hours; about 225,000 word tokens, which is 0.8 to 2.2% of the estimated input.
  - [Vong et al. 2024 PDF](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
- **Model and training.**
  - A contrastive vision encoder and a language encoder, trained on frame-utterance co-occurrence.
  - The authors call it self-supervised ("no outside labels").
  - The vision encoder was "initialized from self-supervision" (pretrained), and was frozen in the linear-probe control.
  - [Vong et al. 2024](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
- **Results.** On **Labeled-S**, a 4-way choice over 22 concepts:
  - CVCL: 61.6%.
  - CLIP (400M web pairs): 66.7%.
  - Linear probe on fully labelled data: 81.6%.
  - Shuffled-pairs control: 26.7% (chance).
  - Random frozen visual features: 38.0%.
  - 11 of the 22 concepts were within 5% of CLIP.
  - [Vong et al. 2024](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
- **Out-of-distribution test (Konkle objects, 64 concepts on white backgrounds).**
  - Overall 34.7% (chance 25%).
  - 16 of 64 concepts above 50%; 42 more above chance.
  - CLIP 99.4%; linear probe 90.7%.
  - Word frequency ranged from 481 examples ("ball") to 3 ("crib", "pizza" and others).
  - [Vong et al. 2024](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
- **Failure modes and stated limits.**
  - "hand" got tied to sand, because "hand" is said mostly during sand play.
  - Visually variable concepts were poor: alignment distance vs accuracy r = -0.65.
  - Stated limits:
    - still frames, not episodes (hurts verbs);
    - passive, not active;
    - multiple epochs, not continual learning;
    - "CVCL learns from transcribed utterances, trading useful speech cues like intonation and emphasis for explicit word boundaries".
  - [Vong et al. 2024](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
- **Follow-up: Vong & Lake 2025.**
  - Used **automatic speech transcription** (so an ASR system, which is pretrained and text-based) on all of SAYCam: more than 500 hours across three children.
  - Networks trained per child acquired word-referent mappings that generalised across videos, children and image domains, with individual differences between children.
  - [arXiv 2507.14749](https://arxiv.org/abs/2507.14749)
- **Räsänen's comment on Vong et al.** They replaced the acoustic input with transcripts, so they show what is possible "if the learner has access to an invariant discrete representation of spoken language". — [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **BabyView (Long, Frank et al. 2024).**
  - High-resolution egocentric child video: v1 had 433 hours from 28 families; v2 has 868 hours from 31 families.
  - Self-supervised vision and language models trained on it "significantly underperform" models trained on curated datasets.
  - The authors leave open whether the cause is data quantity and quality or the difficulty of learning from realistic input.
  - [arXiv 2406.10447](https://arxiv.org/abs/2406.10447)

### Inferences
- No published system yet learns grounded words from a child's **raw audio plus raw pixels** at realistic scale.
- The strongest child-view result (CVCL) supplies word boundaries and word identities through human transcription.

### Gaps
- Orhan, Gupta & Lake 2020 (NeurIPS) and Orhan & Lake 2024 (arXiv 2305.15372) visual-only results were cited in Vong et al. but not opened. They are self-supervised on SAYCam frames; no numbers were retrieved.
- The exact architecture and pretraining method of CVCL's vision encoder (DINO? ResNeXt?) is in the supplementary materials, which were not read.

## 4. Deb Roy: CELL and the Human Speechome Project

### Takeaway
CELL (2002) learned object-shape words from raw infant-directed speech plus camera images with hand-built segmentation and learning mechanisms. Speechome found that the distinctiveness of a word's spatial, temporal and linguistic context predicts when the child first says it better than frequency does.

### Cited Findings
- **Roy & Pentland 2002, "Learning words from sights and sounds" (Cognitive Science 26:113-146).**
  - CELL = Cross-channel Early Lexical Learning.
  - Input: spontaneous infant-directed speech paired with video images of single objects.
  - It learns shape names, treating speech segmentation, referent category formation and word-referent mapping as one process.
  - Uses an MDL-style lexicon criterion.
  - Its "innate mechanisms" are motivated by infant literature.
  - [core.ac.uk PDF](https://core.ac.uk/download/194388072.pdf)
- **Roy, Frank, DeCamp, Miller & Roy 2015, "Predicting the birth of a spoken word" (PNAS 112(41):12663-8).**
  - An ultradense audio-video corpus of one child.
  - Spatial, temporal and linguistic distinctiveness of a word's contexts predicts its age of first production better than frequency.
  - [MIT DSpace](https://dspace.mit.edu/entities/publication/34235563-73d1-4a01-8be6-fe0f843c363f); [PDF](https://cogsci.northwestern.edu/events/2017-2018-events/roy-2015-pnas.pdf)
- **Corpus size conflict.** Brandon Roy's 2013 thesis "The birth of a word" says more than 200,000 hours of audio-video from birth to age 3. A later précis says about 90,000 hours of video. — [thesis](https://dspace.mit.edu/handle/1721.1/79303); [précis](https://web.media.mit.edu/~bcroy/phd/thesis/bcroy-phd_precis.pdf)

### Gaps
- CELL accuracy figures were not retrieved.
- The "caregiver tuning" finding (caregivers simplify utterances around a word's birth; Roy, Frank & Roy 2009, CogSci) was not confirmed in this session.
- Speechome used human transcription for its analyses, so it is not a text-free learner. This is from background knowledge, not verified here.

## 5. Developmental robotics (iCub / DeeChee, Talking Heads, Oudeyer/Kaplan, Asada)

### Takeaway
Robots reached word **forms** from short live interaction (DeeChee) and shared lexicons among robots (Talking Heads). Neither scaled to open-ended meaning. The cited caveats are teacher variability and the separation of form from meaning.

### Cited Findings
- **Lyon, Nehaniv & Saunders 2012 (PLoS ONE 7(6):e38236).**
  - The iCub "DeeChee" starts by babbling syllables and hears speech as an unsegmented sound string, with no word or syllable segmentation assumed.
  - After a few minutes of talking with naive human participants (told to speak as to a small child), its output shifted toward frequently heard syllables and it produced word forms (shape and colour names).
  - It did **not know their meaning**; meaning was a separate part of the iTalk project.
  - Teacher behaviour skewed outcomes: sparse speakers, or praise for anything, pushed it toward non-words.
  - [PMC3374830](https://pmc.ncbi.nlm.nih.gov/articles/PMC3374830); [ScienceDaily](https://www.sciencedaily.com/releases/2012/06/120614074954.htm)
- **Steels, Talking Heads (about 1999-2001; book 2015).**
  - Camera-based agents in Antwerp, Brussels, Paris, Tokyo and London played language games about real scenes.
  - Humans joined on site or online.
  - A 1999 IJCAI paper reports an ontology and shared lexicon built "with no human design or intervention", analysed by coherence and by decreasing polysemy and synonymy.
  - [IJCAI 1999](https://ijcai.org/proceedings/1999/123); [open-access book](https://library.oapen.org/handle/20.500.12657/33193); [FU Berlin record](https://refubium.fu-berlin.de/handle/fub188/19059?show=full)

### Gaps
The following were **not verified in this session**:
- Cangelosi iCub grounding work (e.g., ITALK, Morse et al. epigenetic robotics, Cangelosi & Schlesinger 2015 *Developmental Robotics*);
- Kaplan & Oudeyer intrinsic-motivation and vocal-babbling work (e.g., Moulin-Frier, Nguyen & Oudeyer 2014);
- Asada's cognitive developmental robotics (Asada et al. 2009, IEEE TAMD);
- Talking Heads lexicon size and success rates.

Reasons these lines stalled were not sourced. Commonly cited reasons (not verified here) are:
- hand-designed perception and categories;
- short experiment durations;
- the cost of real-world interaction time.

## 6. Emergent communication in multi-agent RL

### Takeaway
Deep agents in referential games build working codes. Moving the channel from symbols to sound (Eloff, Kamper et al.) produced more redundancy and more compositional protocols, but the work stays at a small-concept-set level.

### Cited Findings
- **Lazaridou & Baroni 2020, "Emergent Multi-Agent Communication in the Deep Learning Era" (arXiv 2006.02419).** A review of language emergence in deep agent communities. It cites Chaabouni, Kharitonov, Bouchacourt, Dupoux & Baroni 2020 (ACL), "Compositionality and generalization in emergent languages". — [arXiv](https://arxiv.org/abs/2006.02419)
- **Eloff, Räsänen, Engelbrecht, Pretorius & Kamper (arXiv 2111.02827, revised 2023).**
  - The Speaker maps symbols through a vocoder to a waveform, sent over a lossy continuous channel. The Listener maps sound to concept. Agents were trained with DQN.
  - Compared with a discrete channel, the acoustic Speaker learns redundancy and more compositional protocols that compensate for channel errors.
  - DQN beat REINFORCE on performance and compositionality.
  - [arXiv](https://arxiv.org/abs/2111.02827v2); [thesis](https://scholar.sun.ac.za/handle/10019.1/127261)

### Gaps
- The review's specific claims on compositionality vs generalisation were not read. From memory, Chaabouni et al. 2020 found that generalisation can occur without compositionality, but this is unverified here.
- Human-interpretability and drift problems in emergent languages were not sourced.

## 7. Data and timescales: how much speech children hear; the sample-efficiency gap

### Takeaway
Simulations budget about 3,200 hours of speech for the first 3 years. Children hear roughly 2 to 7 million words a year. Grounded models used about 1% of one child's experience but looped over it for many epochs. Infants learn ABX-like attunement within months and about 300 words by 18 to 24 months.

### Cited Findings
- **Lavechin et al. 2025:** 50 to 3,200 hours of speech simulates input "up to three years of age", citing Cristia 2023 and Coffey et al. 2024. — [Räsänen 2026](https://arxiv.org/abs/2603.08359)
- **Vong et al. 2024 figures.**
  - Children hear 2 to 7 million words per year (Gilkerson et al. 2017).
  - Children comprehend about 300 words by 18 to 24 months.
  - SAYCam-S (61 hours) is about 1% of waking hours.
  - [Vong et al. 2024](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
- **Input definition matters.** Including overlapping, background and non-linguistic vocalisations can quadruple input estimates (Scaff et al. 2023). Urban vs rural input rates differ consistently (Cristia 2023 review). — [CMCL 2024 summary](https://aclanthology.org/2024.cmcl-1.12.pdf)
- **Bergelson et al. 2023 (PNAS), 1,001 children on six continents.** For every 100 adult vocalisations heard per hour, children produced 27 more. — [PDF](https://knowledge.uchicago.edu/record/10429/files/bergelson-et-al-2023-everyday-language-input-and-production-in-1-001-children-from-six-continents.pdf)
- **Real input is noisy.** Typical speech-to-noise ratio is about 0 to 10 dB. — [Räsänen 2026](https://arxiv.org/abs/2603.08359)

### Inferences
- The gap is less about raw hours than about four other things:
  - noise and real-world scenes;
  - single pass vs many epochs;
  - grounded naming events being sparse;
  - text transcripts standing in for audio.
- At equal hours, STELA's phonetics is infant-like but its lexicon is not.

### Gaps
- The Cristia 2023 primary hours-per-year estimate was not retrieved.
- The Dupoux 2018 in-paper figure for hours heard was not retrieved.
