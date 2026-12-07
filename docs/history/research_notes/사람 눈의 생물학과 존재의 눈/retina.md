# The human retina and early visual sampling: a fact base for the glasses eye

Context for the writer: the target eye has one fixed-focus camera, a 64x40 whole-frame image ("magno"), a 64x64 sharp crop ("fovea/parvo"), about 4 frames/s, phone-class CPU, ~250 ms per frame, no pretrained vision. Every "Glasses eye" line below is an inference, not a cited fact.

Source access note: Watson 2014 (J Vis) and the J Vis landing pages returned HTTP 403, and PubMed abstract pages were blocked by a cookie wall. Curcio 1990 numbers come from the search engine's reading of the PubMed abstract. Strasburger et al. 2011 was read in full text on PMC (first ~100k characters; the crowding chapter was not reached). Mark these accordingly.

## 1. Photoreceptors: cone and rod density, totals, foveal zones

### Takeaway
Cones are packed at ~200,000/mm^2 at the foveal center (with a 3-fold spread between people) and fall off steeply; ~4.6 M cones vs ~92 M rods per eye, with rods peaking in a ring around the fovea and absent from the foveola. The high-acuity zone is tiny: foveola ~1 deg, fovea ~5.2 deg across.

### Cited Findings
- Curcio et al. 1990, "Human photoreceptor topography", J Comp Neurol 292:497-523; 8 retinas from 7 donors aged 27-44 — [PubMed 2324310](https://pubmed.ncbi.nlm.nih.gov/2324310/)
- Peak foveal cone density averages 199,000 cones/mm^2, individual range 100,000-324,000 (over 3x between people) — [PubMed 2324310](https://pubmed.ncbi.nlm.nih.gov/2324310/) (via search-engine reading of the abstract; page itself blocked)
- Totals: 4.6 M cones (4.08-5.29 M) and 92 M rods (77.9-107.3 M) per retina — [PubMed 2324310](https://pubmed.ncbi.nlm.nih.gov/2324310/) (same caveat)
- Cone density drops steeply with distance from the fovea; rod density peaks in a ring at roughly the eccentricity of the optic disk (~20 deg / 3-5 mm) — [PubMed 2324310](https://pubmed.ncbi.nlm.nih.gov/2324310/) (the "~20 deg" figure is the brief's; the abstract wording found speaks of a ring near optic-disk eccentricity)
- Zone sizes (diameters): foveola ~1 deg; fovea 5.2 deg (Wandell 1995); parafovea ~5-9 deg; perifovea ~9-17 deg; macula ~17 deg; "central visual field" in perimetry 60 deg diameter — [Strasburger, Rentschler & Jüttner 2011, J Vis 11(5):13, Ch.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Working definitions in that review: foveal vision < 2 deg eccentricity; peripheral vision > 2 deg; central field < 8 deg radius — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Adaptive-optics imaging in living eyes: cone density differences of ~12% (and ~5% spacing change) are detectable between groups — shows living-eye cone counts are now routinely measured — [Land et al. 2014, PMC4111779](https://pmc.ncbi.nlm.nih.gov/articles/PMC4111779/)

### Inferences
- With fovea ~5 deg out of a ~200 deg field, the high-acuity zone is under ~0.1% of the visual field area (5^2/200^2 ~ 0.06%, crude flat approximation).
- Glasses eye: the 64x64 fovea crop should cover a small angle (a few degrees to ~10 deg of the camera's field) to be "fovea-like"; if it covers e.g. a quarter of the frame it is closer to a parafovea/macula than a fovea.

### Gaps
- Exact rod-free foveola diameter (~0.35 mm, ~1.2 deg in the brief) and rod peak value (~150,000-190,000/mm^2 often quoted) were not verified from a primary text in this session.

## 2. Ganglion cells: counts, types, convergence, receptive-field size vs eccentricity

### Takeaway
About 1 million+ optic nerve fibres carry the output of ~96 M photoreceptors (~100:1 overall). In the central fovea each cone has ~2-3 ganglion cells (more than 1:1, because each cone feeds an ON and an OFF midget); in the periphery many cones converge on one cell. Midget (parvo) cells dominate (~80%, up to 30:1 over parasol centrally); their dendritic trees grow from ~5-10 um centrally to ~225 um peripherally.

### Cited Findings
- Human optic nerve: over one million ganglion-cell axons — [Webvision, Ganglion cell physiology](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)
- Foveal ganglion-to-cone ratio 2.24:1 (Drasdo et al. 2007); earlier estimates 3-4:1 (Wässle et al.) — [Strasburger et al. 2011, Ch.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400). Contested: the number depends on how the displaced foveal ganglion cells (Henle fibre length 406-675 um) are mapped back to cones.
- P:M ratio in LGN ~35:1 below 1 deg eccentricity and ~5:1 at 15 deg (Azzopardi et al. 1999); earlier estimates 10:1 to 16:1 (Grünert et al. 1993) — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Midget cells may outnumber parasol cells by as much as 30:1 in the central retina; human parasol dendritic fields are larger than macaque by ~20% in periphery to ~90% at 5 deg; ON-cell dendritic fields 30-50% wider than OFF — [Dacey & Petersen 1992, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC50193)
- Midget dendritic trees in the central retina ~5-10 um across; 10-fold increase between 2 and 6 mm eccentricity, then a further 3-4-fold increase to a maximum ~225 um in the periphery — [Dacey 1993, J Neurosci](https://sites.uw.edu/dmd/files/2020/09/Dacey-1993-JOFNEURO.pdf) (via search summary of abstract)
- Overall split often quoted: midget ~80% of ~1 M RGCs, parasol ~10%, other types ~10% — secondary source surfaced by search (not verified against a primary; treat as approximate)
- Primate tonic (midget) receptive-field centres ~15 um on the retina (~4 arcmin); phasic (parasol) fields 2-3x larger near the fovea, ~10x larger in the periphery — [Webvision](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)
- Broadband (magno-type) receptive-field centres grow ~13-fold, from 0.1 deg in the fovea to 1.2 deg at 30 deg (De Monasterio & Gouras 1975) — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Spatial resolution roughly equals receptive-field spacing; neighbouring centres sit ~2 Gaussian radii apart — [Webvision](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)
- Watson 2014 gives a closed-form formula for midget RGC receptive-field density over the whole visual field, built from Curcio cone and ganglion topography plus displacement; midget RF density sets a fundamental limit on spatial resolution and declines rapidly with eccentricity — [Watson 2014, J Vis 14(7):15, PubMed 24982468](https://pubmed.ncbi.nlm.nih.gov/24982468/) (abstract only; full text 403). Later work uses it to predict acuity as anatomical Nyquist limit — [PMC5833322 fig.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5833322/figure/i1534-7362-16-2-1-f07)

### Inferences
- A "1:1 fovea / heavy pooling periphery" design matches biology: the glasses' 64x64 crop at native camera pixels is the 1:1 midget analogue; the 64x40 frame (strongly downsampled whole view) is the pooled parasol analogue.
- Biology has both ON and OFF channels at every location; a cheap copy is to feed signed (centre minus surround) values rather than raw intensities, which is equivalent to an ON/OFF pair.

### Gaps
- Watson 2014's exact equation and constants (peak RF density ~33,000 deg^-2, meridian parameters a, r2, re, midget fraction 1/(1+r/41.03)) could not be verified because the paper was blocked; numbers in this parenthesis are from memory and must not be cited without checking.
- No verified per-eccentricity table of parasol field diameters was found.

## 3. Acuity vs eccentricity, cortical magnification, crowding

### Takeaway
Most thresholds grow linearly with eccentricity, S = S0(1 + E/E2), but E2 depends strongly on the task: ~2.5 deg for grating acuity, ~1 deg for Landolt C, ~0.7 deg for vernier, ~3.3 deg for letters. Recognition in the periphery is limited more by crowding (critical spacing ~0.3-0.5 x eccentricity) than by resolution, and the periphery is not just a blurred fovea.

### Cited Findings
- Linear law: M^-1 = M0^-1(1 + E/E2); thresholds S = S0(1 + E/E2); b = S0/E2 — [Strasburger et al. 2011, Ch.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- E2 by task: grating acuity 2.6 (Drasdo 1991), 2.7 (Virsu et al. 1987), ~2.5 (Wertheim 1894); Landolt C 1.14 (Virsu), 1.0 (Weymouth 1958); vernier 0.8 +/- 0.2 (Beard 1997), 0.7 (Levi 1985); letter identification 3.3 (Higgins 1996); stereo acuity 1.23 — [Strasburger et al. 2011, Tables 4-6](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Anstis 1974: threshold letter size fits y = 0.031 + 0.046E (deg); inferred E2 ~2.3; letter size at threshold ~2 standard deviations at 216 cd/m^2 — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400). Caveat from the review: this E2 is inferred, since the fit does not pass through the assumed foveal value.
- Cortical magnification (V1): Horton & Hoyt 1991 E2 = 0.75, M0 = 23.1 mm/deg; Schira 2007 E2 = 0.77, M0 = 24.9; Larsson & Heeger 2006 E2 = 0.785, M0 = 22.5; Duncan & Boynton 2003 E2 = 0.831, M0 = 18.5. Older psychophysical: Rovamo & Virsu 1979 M0 = 7.99 mm/deg; Cowey & Rolls 1974 E2 = 1.746, M0 = 8.55 — [Strasburger et al. 2011, Table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Cortical distance from the fovea follows Schwartz's log form: delta = M0 E2 ln(1 + E/E2) — [Strasburger et al. 2011, Eq.12](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Task scaling: grating/Snellen acuity, orientation discrimination and some CSF measures scale with M; stereo acuity, line bisection, numerosity and low-contrast character recognition do not; 46 reports of grating CSF declining faster than M predicts — [Strasburger et al. 2011, Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Lettvin's point, adopted by the review: in the periphery things "lose the quality of form" rather than going out of focus; a pure-blur theory fails — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Review's conclusion: peripheral pattern recognition is limited by lower representational complexity and processing speed, and cognitive limits are as significant as low-level ones and crowding — [Strasburger et al. 2011, abstract](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Bouma (1970): critical spacing for identifying letters ~half the eccentricity; Pelli & Tillman 2008 generalize this as the Bouma law and define the "uncrowded window"; the constant equals a fixed ~6 mm spacing in V1 — [Pelli & Tillman 2008, Nat Neurosci](https://www.cns.nyu.edu/~msl/courses/2223/Readings/Pelli-NatNeurosci2008.pdf); [supplement](https://www.cns.nyu.edu/~david/courses/perceptionGrad/Readings/Pelli-NatNeurosci2008-supplement.pdf)
- Bouma factor in later work ranges ~0.3-0.5; the rule holds mainly beyond ~1 deg eccentricity — [Coates et al. 2021 review, PMC8556556](https://pmc.ncbi.nlm.nih.gov/articles/PMC8556556) (via search summary). Contested value: 0.5 is an upper/classic value.
- Minimum detectable motion shift ~1/3 deg in the fovea (Basler 1906), rising steeply with eccentricity — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)

### Inferences
- With E2 ~2.5 deg, acuity at 10 deg is ~1/5 of foveal, at 30 deg ~1/13; so a whole-frame image downsampled ~10x relative to the fovea crop is about right for content 20-30 deg out.
- Crowding implies the whole-frame image should not be expected to recognise objects; its job is "where / something moved / roughly what blob", and recognition should require a fixation (moving the crop). This matches the existing magno/parvo split.
- Glasses eye: if the camera is ~70-80 deg wide and the frame is 64 px wide, each whole-frame pixel is ~1.2 deg, which matches human resolution at roughly 20-30 deg eccentricity (letter threshold ~0.031+0.046E deg gives ~1.0-1.4 deg there). This is a coincidence worth noting: the 64x40 frame is roughly "human mid-periphery" resolution everywhere, i.e. it is coarser than human near-periphery (2-10 deg) and finer than far periphery.

### Gaps
- Bouma constant and uncrowded-window numbers were taken from search summaries, not full texts.
- Crowding chapter of Strasburger 2011 was not reached.

## 4. Temporal properties: magno vs parvo, flicker, motion in periphery

### Takeaway
Magno (parasol) cells are faster, more transient, higher contrast gain and saturate; parvo cells are sustained and peak at lower temporal frequencies (~10 vs ~20 Hz in macaque LGN). Flicker sensitivity rises toward the periphery for large stimuli; double-pulse resolution worsens with eccentricity (32 ms fovea -> 51.5 ms at 20 deg).

### Cited Findings
- Macaque LGN: parvocellular units most sensitive near 10 Hz, magnocellular near 20 Hz; magno sensitivity falls more steeply below its optimum; magno cells have higher contrast sensitivity and saturate at high contrast, parvo rarely saturate — [Derrington & Lennie 1984, J Physiol](https://www.cns.nyu.edu/~tony/vns/readings/derrington-lennie-1984.pdf)
- Magno cells show contrast gain control (response phase advances with contrast); not seen in parvo — [Benardete & Kaplan / related, PMC2278453](https://pmc.ncbi.nlm.nih.gov/articles/PMC2278453) (via search summary)
- Marmoset: koniocellular contrast sensitivity lies between parvo and magno; many konio cells resemble parvo in temporal transfer properties — [PMC2269368](https://pmc.ncbi.nlm.nih.gov/articles/PMC2269368)
- Conduction: tonic (parvo/midget) fibres ~2 m/s, phasic (magno/parasol) ~4 m/s — [Webvision](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)
- Double-pulse resolution threshold 32.0 ms in the fovea rising to 51.5 ms at 20 deg (Poggel & Strasburger 2004); slope 4.96 ms/deg up to 2.5 deg, 0.5 ms/deg beyond 5 deg — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Critical flicker fusion: Granit-Harper law CFF = k log(area), k independent of eccentricity; Ferry-Porter slope increases with eccentricity (Tyler & Hamer); CFF rises toward the periphery up to ~30-60 deg (Hartmann 1979); periphery more flicker-sensitive (50 Hz TV flicker seen peripherally); temporal CSF independent of eccentricity up to 30 deg nasal (Virsu 1982) — [Strasburger et al. 2011, Ch.3.6.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Simple reaction time grows with eccentricity, ~0.5-1.8 ms/deg depending on study — [Strasburger et al. 2011, Ch.3.6.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- RGC spike-correlation time scales: <=10 ms in moderate light, >=50 ms in dim rod light — [Webvision](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)

### Inferences
- At 4 frames/s (Nyquist 2 Hz) the glasses eye sits far below either stream's peak (10-20 Hz); it cannot copy magno temporal resolution. What it can copy is the *kind* of signal: magno = frame difference / transient (change since last frame) at low resolution with a contrast-normalising nonlinearity; parvo = sustained, high-resolution content.
- Since motion sensitivity is the periphery's strength, the 64x40 frame-difference channel is the natural driver for where to move the crop.

### Gaps
- A verified foveal CFF number (~50-60 Hz at high luminance) was not retrieved from a primary source in this session.
- Relative cell counts of konio vs parvo vs magno in human retina were not verified.

## 5. Retinal compression, coding and energy cost

### Takeaway
The retina compresses ~96 M receptors into ~1 M fibres; a mammalian retina transmits on the order of 10^6 bits/s (guinea pig 875 kbit/s; human extrapolated ~10 Mbit/s). Signalling is expensive (10^4-10^7 ATP per bit), which pushes toward sparse, decorrelated codes.

### Cited Findings
- Guinea pig retina (~10^5 RGCs) on natural movies: ~875,000 bits/s total; 6-13 bits/s per cell; brisk cells send more bits/s, sluggish cells more bits per spike — [Koch et al. 2006, Curr Biol, PMC1564115](https://pmc.ncbi.nlm.nih.gov/articles/PMC1564115)
- Human extrapolation (~10^6 RGCs) ~10 Mbit/s, "Ethernet speed" — press material, an extrapolation not a measurement — [EurekAlert 2006](https://www.eurekalert.org/news-releases/468943)
- Metabolic cost: Laughlin, de Ruyter van Steveninck & Anderson 1998 (Nat Neurosci 1:36-41) estimate millions of ATP per bit for blowfly photoreceptors / graded interneurons (~10^6-10^7), and ~10^4-10^5 per bit across one chemical synapse — [doi 10.1038/236](https://www.doi.org/10.1038/236); [Schreiber et al. 2002](https://epub.ub.uni-muenchen.de/14825/1/schreiber_etal_2002.pdf) (">100,000 ATP per bit per synapse"). Exact values not read in the original.
- Attwell & Laughlin 2001: signalling takes a large share of grey-matter energy, mostly Na+ pumping after spikes and synaptic currents, which favours energy-efficient codes and wiring — [PubMed 11598490](https://pubmed.ncbi.nlm.nih.gov/11598490/). Later revisions: action-potential cost was overestimated (Na+ overlap too high in 2001) — [PMC3390818](https://pmc.ncbi.nlm.nih.gov/articles/PMC3390818); Harris & Attwell 2012 put resting potential at 15% of grey-matter energy — [PMC4560575](https://pmc.ncbi.nlm.nih.gov/articles/PMC4560575)
- Overall photoreceptor-to-fibre ratio ~96 M : ~1 M ~ 100:1 follows from Curcio totals and Webvision fibre count — [PubMed 2324310](https://pubmed.ncbi.nlm.nih.gov/2324310/); [Webvision](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)
- Webvision: neighbouring receptive fields tile with centres ~2 Gaussian radii apart; low-pass filtering attenuates near-Nyquist frequencies ~5x (anti-aliasing) — [Webvision](https://www.webvision.pitt.edu/book/part-iii-retinal-circuits/ganglion-cell-physiology/)

### Inferences
- Compression is not uniform: almost no convergence in the fovea, very heavy in the periphery. The glasses eye's budget (64x40 + 64x64 = 6,656 values per frame, ~27k values/s at 4 Hz) is ~400x below the human optic nerve's ~10^6 fibres, so the space-variant split is the right lever.
- Efficient-coding principles (centre-surround whitening, decorrelation over time, sparse codes) can be implemented as fixed cheap filters before learning, but under the "no pretrained vision" rule they would count as innate bedrock, comparable to the retina itself (which is innate wiring, not learned).

### Gaps
- Barlow 1961, Atick & Redlich 1990/1992 and Olshausen & Field 1996 were not retrieved in this session; their claims (redundancy reduction; centre-surround as optimal whitening at high SNR, low-pass smoothing at low SNR; sparse coding of natural images yields V1-like Gabor filters) are standard but need citations before use.

## 6. Space-variant (log-polar) sampling in robotics

### Takeaway
Schwartz's complex-log model of retina-to-cortex mapping (cortical distance ~ M0 E2 ln(1+E/E2)) is the basis of log-polar sensors used in robotics; a 2010 review covers their use for tracking, vergence and flow.

### Cited Findings
- Cortical distance follows a log law, delta = M0 E2 ln(1 + E/E2) (Schwartz form with E2 offset avoiding the singularity at the centre) — [Strasburger et al. 2011, Eq.12-13](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Traver & Bernardino 2010, "A review of log-polar imaging for visual perception in robotics", Robotics and Autonomous Systems 58(4):378-398; focuses on robotic applications beyond earlier reviews of mapping templates and foveated sensors — [PDF](https://vislab.isr.tecnico.ulisboa.pt/wp-content/uploads/2012/12/10-ras-traver.pdf)
- Earlier survey: Bolduc & Levine 1998, space-variant data reduction for robotic vision — cited in [Springer 2023 review](https://link.springer.com/content/pdf/10.1007/s10514-023-10107-7.pdf) (via search summary)

### Inferences
- For a phone CPU, a full log-polar remap of each frame is cheap (a lookup table), but the existing two-resolution scheme (coarse whole + sharp crop) already captures most of the data reduction with simpler code; a middle ring (e.g. a 2x-downsampled annulus around the crop) would approximate the steep E2 ~1-3 deg fall-off better than two hard levels.

### Gaps
- The Traver review PDF could not be text-extracted here, so no specific sensor sizes, data-reduction ratios or rotation/scale-invariance claims are cited. Schwartz 1977 (Biol Cybern) itself not retrieved.

## 7. Field of view and the high-acuity fraction

### Takeaway
Total horizontal field is ~200-214 deg (temporal extent ~90-107 deg per eye); only the central ~5 deg (fovea) is high-acuity, and performance plateaus only to ~20 deg vertical / 35 deg horizontal.

### Cited Findings
- Peripheral vision extends to about 214 deg horizontal diameter — [Strasburger et al. 2011, Ch.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- Temporal field extends to ~107 deg (Harvey & Pöppel 1972), limited by the test spot; a performance plateau to ~20 deg vertical and ~35 deg horizontal — [Strasburger et al. 2011, Ch.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)
- The review's original statement of ~90 deg lateral extent was later corrected — [Correction, PMC11033599](https://pmc.ncbi.nlm.nih.gov/articles/PMC11033599/) (content of the correction not read)
- Isopters are horizontal ellipses; minimum discernible letter size roughly proportional to eccentricity up to the blind spot (Aubert & Foerster 1857) — [Strasburger et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC11073400)

### Inferences
- A typical glasses camera (~70-80 deg diagonal, an assumption) covers only the central third of the human horizontal field; the being has no far periphery at all. Motion "from the side" that humans would catch will be invisible; head movements of the wearer are the only way to scan wider.
- Fraction of field that is high-acuity: fovea 5.2 deg in ~200 deg field -> well under 1% of area.

### Gaps
- Binocular overlap (~120 deg) and exact correction value not verified.
