# How infants come to perceive objects as separate things (birth to ~18 months), and what it implies for an artificial eye

Scope note: about 19 tool calls. Several primary PDFs (PMC, UCLA babylab, Indiana sitehost, Harvard LDS) could not be fetched (captcha, 500, refused connection, certificate errors, 404). Where a fact comes only from a search-result summary or secondary citation rather than the fetched primary text, it is marked "(secondary)". Facts from memory that I could not verify in this session are listed under Gaps, never as findings.

## 1. Core object principles (Spelke) and the static-vs-motion evidence

### Takeaway
Spelke (1990) proposed that young infants carve scenes into objects by principles of how bodies move (cohesion, boundedness, rigidity, no action at a distance), not by static Gestalt similarity. The rod-and-box evidence: at 4 months common motion unifies an occluded rod, a stationary rod does not; newborns see the rod as broken even with motion, and 2-month-olds fail in standard displays. So "things move together" is the earliest working object cue, and static appearance cues (color, form, features) come in later (by about 4.5-8 months) and are partly learned.

### Cited Findings
- Spelke, "Principles of Object Perception," Cognitive Science 14, 29-56 (1990) proposes four principles: cohesion, boundedness, rigidity, no action at a distance; the paper ties them to constraints on how physical bodies move. — [Spelke 1990 PDF listing (search result)](https://www.harvardlds.org/wp-content/uploads/2017/01/Spelke1990-1.pdf) (PDF returned 404 on fetch; secondary)
- Paraphrase of the principles (secondary, course page quoting the paper): cohesion = surface points belong to the same object only if a connected path of surface points links them; boundedness = no connected path means distinct objects; rigidity = objects are interpreted as moving rigidly when possible; no action at a distance = separated objects interpreted as moving independently when possible. — [Butterfill "Origins of Mind" unit](https://origins-of-mind-milan.butterfill.com/units/unit_171.html)
- Later literature restates cohesion as an object keeping "a single bounded contour over time" (citing Spelke 1990, 1994). — [Spelke 1994 Initial knowledge (search listing)](https://web.eecs.umich.edu/~stellayu/teach/2023action/papers/1994spelkeInitialKnowledge.pdf) (secondary)
- Kellman & Spelke (1983): 4-month-olds habituated to a rod moving behind a box then look longer at a broken rod than a complete rod, i.e. they perceived one rod; unity was obtained only when the visible parts underwent common motion; 4-month-olds failed to perceive the unity of a stationary center-occluded rod. — [Kellman & Spelke 1983 PDF](https://kellmanlab.psych.ucla.edu/files/kellman_spelke_1983.pdf) (summarized from search snippet)
- Newborns reverse the pattern: after habituation to a moving occluded rod, neonates prefer the complete rod (i.e. they had seen two pieces) (Slater et al. 1990; replicated in direction by Slater, Johnson, Kellman & Spelke 1994). One proposed reason is poor depth perception/acuity (the depth gap was about 4 mm in the display, possibly not resolved). — [Slater, Johnson, Kellman & Spelke 1994](https://kellmanlab.psych.ucla.edu/files/slater_johnson_kellman_spelke_1994.pdf) (secondary)
- Johnson, Cohen et al. (2003) tested 2- and 4-month-olds; the younger infants gave no evidence of unity perception in either display. — [Johnson, Cohen et al. 2003](https://www.babylab.ucla.edu/wp-content/uploads/sites/8/2016/09/JohnsonCohen_etal_2003.pdf) (secondary)
- Johnson (2010) review: young infants' visual world is described as fragmented, made of surfaces moving unpredictably rather than coherent objects; three kinds of learning build object knowledge: association, active assembly (oculomotor/scanning), and visual-manual exploration. By 4 months infants use a range of Gestalt information for unity; unity perception emerges over the first several postnatal months. — [Johnson 2010, "How infants learn about the visual world," PMC2992385](https://pmc.ncbi.nlm.nih.gov/articles/PMC2992385) (abstract-level, secondary)
- Kellman (2001) disputes Needham/Baillargeon's framing that spatial contiguity implies one object, calling the assumption that continuous surfaces belong to one object "simply incorrect" (contested area: which static cues count). — [Kellman 2001](https://kellmanlab.psych.ucla.edu/files/kellman_2001.pdf) (secondary)

### Inferences
- Developmental order that the evidence supports: (a) newborn: surfaces, poor depth, no unity across occlusion; (b) ~2 months: unity only under easy conditions; (c) ~4 months: common motion unifies; (d) ~4.5-8 months: static features and form start to segregate stationary objects; (e) ~12 months: kind/property used for identity (see section 4).
- For the agent's eye: the first grouping signal should not be appearance similarity in code space but "these pixels/patches move together, relative to background, after own-motion is discounted." A code space trained only on static frames at 4 fps lacks the very cue infants start from.

### Gaps
- Could not fetch Spelke 1990 or Johnson 2010 full text; exact statements, numbers of infants, and effect sizes are not verified here.
- The 2-month success under reduced occluder height (Johnson & Aslin 1995, Dev Psych) is from memory, not verified this session. Same for Johnson, Slemmer & Amso 2004 (perceivers scan the rod parts more than non-perceivers at 3 months).
- Innate (Spelke) vs learned (Johnson, constructivist) origins of the principles remain contested; I found no single source resolving it.

## 2. Motion as the primary cue: common fate, parallax, self-produced motion

### Takeaway
Across studies, the motion of the object relative to its background (common fate) is the first reliable cue for unity and segregation; infants also need enough depth/acuity to separate planes. Self-produced motion (head, hands) creates the views that make objects separable. Direct numbers on motion parallax for object segregation were not found in this session.

### Cited Findings
- Common motion appears necessary in the rod-and-box paradigm at 4 months; static displays fail. — [Kellman & Spelke 1983](https://kellmanlab.psych.ucla.edu/files/kellman_spelke_1983.pdf)
- Newborn failure may reflect inability to see that rod and occluder are at different depths (rod seen as moving in same plane as occluder). — [Slater et al. 1994](https://kellmanlab.psych.ucla.edu/files/slater_johnson_kellman_spelke_1994.pdf) (secondary)
- 2- and 4-month-olds will complete a 3D shape behind occlusion in displays of fully rotating 3D forms (Soska & Johnson 2008). — [Soska & Johnson 2008](https://www.babylab.ucla.edu/wp-content/uploads/sites/8/2016/09/SoskaJohnson2008.pdf) (secondary)
- Johnson (2010) lists oculomotor patterns (how infants scan) and manual experience as self-produced routes into object knowledge. — [Johnson 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2992385) (secondary)

### Inferences
- The agent has a head but no hand. Head motion gives motion parallax for free: near objects shift more than far background. Grouping patches by shared residual motion after accounting for own head motion is the closest analogue of common fate available to it.
- 4 fps is coarse for motion: between frames at 250 ms, a turning head moves the view a lot; correspondence between frames gets hard. This is an engineering risk, not an infant finding.

### Gaps
- No verified numbers on motion parallax / kinetic depth cue onset (e.g., Yonas, Granrud, Arterberry work on kinetic and pictorial depth by age) were retrieved.
- Gibson's affordances not researched in this session.

## 3. Action and hands: sticky mittens, sitting, visual-manual exploration

### Takeaway
Infants' own manual action changes what they see and advances object perception. Sticky mittens (velcro mittens letting pre-reaching 3-month-olds "pick up" toys) increased later object looking and exploration; self-sitting and visual-manual exploration predict 3D object completion. Hands bring objects close, rotate them and present many views of one thing in quick succession.

### Cited Findings
- Needham, Barrett & Peterman (2002), Infant Behavior & Development: after mitten enrichment sessions, 3-month-olds showed more object engagement and more sophisticated exploration strategies than untrained peers. — [Needham et al. 2002 PDF](https://bernard.pitzer.edu/~dmoore/2002_Needham et al_Sticky Mittens_IBD.pdf) (PDF unreadable; summary from search snippet)
- Duke press release: mitten-experienced babies looked at objects more, whether or not they still had the mittens on, and showed more cross-sensory exploration. — [Duke Today 2002](https://www.today.duke.edu/2002/09/mittens0902.html)
- Wiesen, Watkins & Needham (2016): active motor training effects on object exploration lasted beyond the training period. — [Frontiers in Psychology 2016](https://www.frontiersin.org/articles/10.3389/fpsyg.2016.00599/full) (secondary)
- Soska, Adolph & Johnson (2010), Developmental Psychology 46(1), 129-138: self-sitting experience and visual-manual exploration skill predicted looking at a novel incomplete object in a 3D-completion habituation task; sitting improved visual inspection of objects infants handled. — [ERIC record EJ871398](https://searchworks.jioinstitute.edu.in/articles/eric__EJ871398); [PDF](https://www.babylab.ucla.edu/wp-content/uploads/sites/8/2016/09/Soska_etal2010.pdf) (PDF fetch failed, abstract-level)
- When toddlers hold objects, the held object becomes big and centered in their field of view; naming during these moments supports word learning (Yu & Smith 2012, as cited by Schroer & Yu). — [Yu & Smith 2012 PDF (listing)](https://cogdev.sitehost.iu.edu/labwork/SmithYu_EmbodiedAttention.pdf) (secondary)

### Inferences
- The agent lacks a hand, so it lacks the strongest infant curriculum: one object held close, filling the view, rotated through many views, with the background stable. Substitutes: (a) the wearer's hands acting on objects (seen often in a first-person glasses camera), (b) its own head turns as active viewing, (c) tracking an object across consecutive frames so all views of it are tied together ("same thing because continuous in time") — which is exactly the TC-S lesson from Orhan et al. (section 5).
- Sitting frees hands and stabilizes the view; for the agent, intervals where the head is still are the analogue of a stable base: within those, motion belongs to the world, not the self.

### Gaps
- Exact Needham 2002 design (from memory: ~3-month-olds, about a dozen ~10-minute home sessions over ~2 weeks) is unverified this session.
- Ages in Soska et al. 2010 (from memory 4.5-7.5 months) unverified.
- Needham 2017 sticky-mittens follow-ups (e.g., Libertus & Needham) not retrieved.

## 4. Featural vs spatial cues; individuation by property and kind

### Takeaway
Infants come to use object features for segregation and individuation gradually: about 4.5 months for simple features in segregation; by 8 months appearance outranks spatial relations; but using property/kind differences to decide "two objects, not one" when spatiotemporal evidence is absent appears only around 12 months (Xu & Carey 1996) and is linked to word comprehension (contested).

### Cited Findings
- Needham (1992 dissertation): six experiments with 4- and 8-month-olds on adjacent, partly occluded objects; 4-month-olds can use at least four knowledge sources including spatial relations and appearance; 8-month-olds weighted surface appearance above spatial relations and also weighted adjacent objects' physical properties. — [Needham dissertation, IDEALS Illinois](https://ideals.illinois.edu/items/72284) (secondary)
- Needham (1998): infants as young as 4.5 months can use simple object features to determine where object boundaries lie. — [Needham, Baillargeon & Kaufman 1997 PDF / related listing](https://labs.psychology.illinois.edu/ICL/articles.old/Needham_Baillargeon_Kaufman_1997.PDF) (secondary)
- Needham, Baillargeon & Kaufman (1997) propose a taxonomy of configural, physical, and experiential cues; argue spatial information alone cannot separate adjacent objects, so object knowledge is needed. — [Needham, Baillargeon & Kaufman 1997](https://labs.psychology.illinois.edu/ICL/articles.old/Needham_Baillargeon_Kaufman_1997.PDF) (secondary)
- Needham, Cantlon & Ormsbee Holley (2006): 8.5-month-olds use category knowledge and object attributes in segregation. — [Cognitive Psychology 2006](https://www.cmu.edu/dietrich/psychology/caoslab/pdf/Needham, Cantlon, Ormsbee Holley_Cognitive Psychology_2006.pdf) (secondary)
- Wilcox (1999): object individuation using shape, size, pattern, color develops in a sequence across the first year (shape/size before pattern before color). — [Wilcox 1999](https://fau.edu/science/psychology/documents/1999-wilcox-object-individuation-infants-use-of-shape-size-pattern-and-color.pdf) (title-level; sequence detail from memory, verify)
- Xu & Carey (1996), Cognitive Psychology 30, 111-153: at 4 and 10 months infants use spatiotemporal information to individuate; with only property/kind differences (e.g., duck vs ball, truck vs elephant emerging alternately from one screen), 10-month-olds fail and 12-month-olds succeed. Authors hypothesize 10-month-olds lack basic-level sortal (kind) concepts. — [Xu 1996 PDF (Harvard LDS)](https://www.harvardlds.org/wp-content/uploads/2018/05/Xu-Infants’-metaphysics-The-case-of-numerical-identity..pdf) (secondary)
- Contested: 10-month-olds who comprehended more than 2 words succeeded in the property/kind condition; those knowing 0-1 words did not (word comprehension, not only age). — [Xu 2002 (Berkeley)](https://www.ocf.berkeley.edu/~babylab/Xu(2002).pdf) (secondary)
- Wilcox & Baillargeon (1998): object individuation in young infants via occlusion events / event-monitoring tasks shows features can be used earlier in some tasks — part of the contest over the Xu & Carey age. — [Wilcox & Baillargeon 1998](https://fau.edu/science/psychology/documents/1998-wilcox-baillargeon-object-individuation-in-infancy-use-of-occlusion-events.pdf) (secondary)

### Inferences
- Order for the eye: first "where and how it moves" (spatiotemporal track), then features that ride along with the track, then kind. An eye that tries to group recurring things purely by feature similarity is attempting the late (10-12 month) skill without the early scaffolding.
- Words (or for this agent, the wearer's voice naming things) may help kind-level grouping; this is consistent with the Xu word-comprehension finding and with Vong et al. 2024 (section 5).

### Gaps
- Exact effect sizes, sample sizes for Xu & Carey not retrieved.

## 5. Infant egocentric views and machine learning from them

### Takeaway
Head-camera data show the infant's visual diet is self-made and ordered: faces dominate early (15 min per waking hour in the youngest vs 5 min in older infants), hands and held objects later; toddlers' held objects appear big, centered and unoccluded. CNNs trained on toddler views learn better object models than on adult views from the same scenes. Self-supervised learning on a child's head-camera video (SAYCam) yields usable but distributed category features; the best objective treats frames close in time (~5 min segments) as the same class.

### Cited Findings
- Smith, Jayaraman, Clerkin & Yu (2018), Trends in Cognitive Sciences 22(4), 325-336: infants' visual environments change systematically with motor development, effectively creating a curriculum; this structure challenges assumptions of statistical learning and can inform models. — [UEA eprint](https://ueaeprints.uea.ac.uk/id/eprint/69255/); [PMC5866780](https://pmc.ncbi.nlm.nih.gov/articles/PMC5866780) (PMC blocked by captcha; abstract-level)
- Jayaraman, Fausey & Smith (2015), PLoS ONE: head cameras on 22 infants aged 1-11 months in daily activities, over 72,000 scenes; faces present 15 minutes in every waking hour for the youngest but only 5 minutes for the oldest. — [PMC4445910](https://pmc.ncbi.nlm.nih.gov/articles/PMC4445910) (secondary)
- Fausey, Jayaraman & Smith (2016), "From faces to hands," 1-24 months: first report of visual frequency of faces and hands in infants' everyday scenes; shift from faces to hands. — [PMC4856551](https://pmc.ncbi.nlm.nih.gov/articles/PMC4856551) (secondary; percentages not retrieved)
- Jayaraman, Fausey & Smith (2017), Developmental Psychology: face frequency in head-camera views decreases systematically and markedly over the first year and a half. — [UEA portal](https://research-portal.uea.ac.uk/en/publications/why-are-faces-denser-in-the-visual-experiences-of-younger-than-ol/) (secondary)
- Yu & Smith (2012), Cognition 125, 244-262: head cameras on toddlers and parents during toy play; the held object dominates the toddler's head-camera image, much larger because close and unoccluded; not all parent labels refer to the dominant object. Head cameras track head, not eye direction. — [Yu & Smith 2012 PDF listing](https://cogdev.sitehost.iu.edu/labwork/SmithYu_EmbodiedAttention.pdf); [Yurovsky et al. 2013](https://dll.sitehost.iu.edu/papers/2013_Yurovsky_DevSci-SR.pdf) (secondary)
- Bambach, Crandall, Smith & Yu (2018), NeurIPS: CNNs trained on toddler head-camera data produced significantly better object models than on adults' egocentric data in the same environment; attributed to many similar large, high-quality object views plus more varied rare views. — [NeurIPS 2018 abstract](https://papers.nips.cc/paper/2018/hash/48ab2f9b45957ab574cf005eb8a76760-Abstract.html)
- Orhan, Gupta & Lake (2020), NeurIPS (fetched): SAYCam, three children (S, A, Y), ~500 h total (221/141/137 h), 6-32 months, 1-2 h/week; models trained on ~150-200 h; MobileNetV2; best objective "temporal classification" (TC-S) at 5 fps with 288-s (~5 min) segments as classes, plus color/grayscale augmentation; optimal time scale "fairly long (~5 minutes)"; temporal classification beat contrastive models and sometimes the ImageNet-trained model on linear readout of Labeled-S (26 classes, ~58K frames); ImageNet top-1 linear probe TC-S 20.9%, TC-A 18.1%, TC-Y 17.6%, MoCo-V2-S 16.4%, all children combined ~25%, untrained 1.2%; units with high class selectivity were for carseat, computer, floor; single features generally not very selective (class information distributed). Limitations stated: data ~one week of visual experience over two years (~2 orders of magnitude short), video only, no embodiment/haptics/language, unrealistic augmentations. — [Orhan et al. 2020 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2007.16189)
- Orhan et al. 2024 follow-up extends to video models from a child's perspective. — [arXiv 2402.00300](https://arxiv.org/html/2402.00300v2) (not read in detail)
- Vong, Wang, Orhan & Lake (2024), Science 383, 504-511: CVCL trained on ~61 h of one child's paired video and transcribed speech (about 6-25 months); learned word-referent mappings; ~2/3 correct on 4-way choice for seen referents, ~1/3 (above 25% chance) on novel images; caveats: text not speech, static frames not episodes. — [Vong et al. 2024 PDF](https://Gwern.net/doc/ai/nn/cnn/2024-vong.pdf); [MPI blog](https://www.mpi.nl/blog/simple-start-super-skill) (secondary for accuracy figures)
- 2023 NeurIPS curriculum paper with infant egocentric video reports a developmentally ordered visual diet produced the strongest learning. — [NeurIPS 2023 paper](https://papers.neurips.cc/paper/2023/file/a9ad92a81748a31ef6f2ef68d775da46-Paper-Conference.pdf) (secondary)

### Inferences
- The strongest single engineering lesson for an eye that fails to group recurring things: tie together frames close in time as "the same" (temporal-slowness / temporal classification). Orhan's best time window was minutes long, not frames. At 4 fps, a 5-minute window is ~1,200 frames.
- Even with 150-200 h, categories were distributed and weakly selective; a small eye with far less data should expect object grouping to be weak unless the data is curated by attention (held/close/centered views) as toddlers' data is.
- Glasses on an adult wearer give adult-like views (objects small, far, cluttered), which Bambach et al. found worse for learning than toddler views. Moments when the wearer holds or looks closely at something are the toddler-like subset; weighting nightly learning toward them is the analogue of the infant curriculum.

### Gaps
- Exact percentages of hands/objects by age (Fausey 2016), held-object view sizes (Yu & Smith 2012: e.g. percent of image), and sustained-attention durations could not be retrieved (PMC and IU PDFs blocked).
- Bambach 2018 numeric accuracies not retrieved.

## 6. Object permanence, tracking, and identity across days

### Takeaway
Violation-of-expectation studies suggest that by 2.5 months infants represent an occluded object's continued existence and trajectory (Aguiar & Baillargeon 1999), though younger infants' expectations are limited (e.g., they do not yet use the height of a window). Identity over long gaps (same object across days) is not directly measured in this literature; it rests on recognition memory and later kind concepts. Methods and interpretation (rich vs lean) are contested.

### Cited Findings
- Aguiar & Baillargeon (1999), Cognitive Psychology 39, 116-157: 2.5-month-olds habituated to a toy mouse moving behind a screen looked reliably longer when the mouse failed to appear in the gap between two screens; they looked about equally at high- and low-window events, i.e. not surprised when the mouse failed to appear in the low window (height not yet used). — [Baillargeon 2004, Current Directions](https://www.psy.miami.edu/_assets/pdf/rpo-articles/baillargeon-2004.pdf); [Illinois experts record](https://experts.illinois.edu/en/publications/25-month-old-infants-reasoning-about-when-objects-should-and-shou/) (secondary)
- Reviews report several (six cited) demonstrations that very young infants detect violations in occlusion, containment, covering events. — [PMC4241364](https://pmc.ncbi.nlm.nih.gov/articles/PMC4241364) (secondary)
- Wilcox & Baillargeon (1998): infants use occlusion events (e.g., a different-looking object appearing from behind a too-narrow screen) to individuate objects. — [Wilcox & Baillargeon 1998](https://fau.edu/science/psychology/documents/1998-wilcox-baillargeon-object-individuation-in-infancy-use-of-occlusion-events.pdf) (secondary)

### Inferences
- "Same thing" at short time scales = continuity of path behind occluders; at long time scales the infant relies on recognition from features learned while tracking. For the agent: within a day, continuity of tracks; across days (nightly learning), only features that were tied to tracks during the day can carry identity forward. Grouping across days without within-day tracks is unsupported by the developmental order.

### Gaps
- Found no primary study directly measuring infants' recognition that a specific object is the same object across days (vs same kind). Long-term familiarity/recognition-memory literature (e.g., Rovee-Collier mobile studies) not retrieved.
- Lean vs rich interpretation critiques of Baillargeon (e.g., perceptual novelty accounts) not retrieved; flagged as contested.
