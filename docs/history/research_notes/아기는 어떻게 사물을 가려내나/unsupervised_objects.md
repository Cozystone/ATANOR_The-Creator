# Unsupervised / self-supervised object discovery from raw first-person video (no labels, no pretrained models) - what a small glasses agent could realistically do

Target agent for every "adopt" line: small eye trained from scratch on its own 64x40 frames (plus 64x64 fovea) at 4 fps from smart glasses, head motion known from IMU, nightly training on one desktop GPU, no pretrained vision.

## 1. Motion-based segmentation ("what moves together is one object") and slot models on video

### Takeaway
Motion is the one cue that reliably turns into object masks without labels: a 4.77M-parameter slot-style network trained only on optical flow reaches 68.3 J on DAVIS2016 (supervised SOTA ~80-84), and noisy motion masks are enough to teach a single-frame network to find objects even when they stand still (Pathak 2017; Bao 2022). But nearly all real-video results lean on an optical-flow estimator that was itself trained with supervision (RAFT, PWC-Net), on high frame rates, and on one dominant moving object; fully unsupervised slot models still fail on realistic video unless given flow/depth targets plus first-frame location hints.

### Cited Findings
**Pathak et al. 2017, "Learning features by watching objects move" (CVPR)**
- Pipeline: run unsupervised motion segmentation on videos, use the masks as "pseudo ground truth", train a ConvNet to predict the mask from a single static frame (no motion input) — [Pathak et al. 2017, arXiv 1612.06370](https://arxiv.org/abs/1612.06370)
- Motivation explicitly developmental: infants and newly sighted congenitally blind people over-segment static objects but group correctly when things move (common fate); static grouping is acquired later, possibly bootstrapped by motion — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- Motion segmenter: "uNLC" = NLC (Faktor & Irani) with its supervised edge detector replaced by unsupervised superpixels; per-frame motion saliency (pixels moving in a static frame, or moving differently from the dominant motion), averaged over superpixels, propagated across frames by nearest-neighbour voting on colour-histogram + HOG features; authors stress no supervised learning anywhere in the pipeline — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- Data: ~700,000 YFCC100m videos, pruned to 205,000; 5-10 frames sampled per shot = 1.6M frames. Pruning heuristics: discard frames with >80% or <10% foreground, or >10% foreground pixels near the border — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- uNLC "often fails on videos in the wild" (multiple objects, multi-shot videos, compression, low resolution); masks are "noisy and often grossly incorrect". Training uses a trimap: p<0.4 negative, p>0.7 positive, rest ignored — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- The student beats its teacher: on DAVIS/FBMS/VSB, mean IoU uNLC 13.1% vs ConvNet 24.8% (precision 15.4 vs 29.9, recall 45.8 vs 59.3) — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- Representation quality grows roughly logarithmically with number of training frames; best among unsupervised methods for VOC detection, especially with only 150 labelled images, but trails ImageNet-supervised and COCO-mask-supervised versions "by a significant margin". With perfect COCO masks (no class labels) the net is within ~5 AP of ImageNet pretraining — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- Robustness test: degrading COCO masks (eroding/dilating boundaries, truncating) left representation quality largely intact — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)

**Yang et al. 2021, "Self-supervised video object segmentation by motion grouping" (ICCV)**
- Input is optical flow only; CNN encoder -> slot-attention-like iterative binding with 2 learnable queries (object vs background), T=5 iterations -> CNN decoder that reconstructs the flow as a layered composition; loss = flow reconstruction + entropy + a permutation-invariant consistency loss across flows from different frame gaps (handles objects static for some frames) — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- Flow source: PWC-Net and RAFT (both supervised flow networks) and ARFlow (self-supervised) were compared; RAFT was best and used for final results — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- Model: VGG-style, 4.77M parameters, >80 fps at 128x224; batch 64, ~300k iterations — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- Results (J mean, no manual labels): DAVIS2016 68.3, SegTrackv2 58.6, FBMS59 53.1; previous unsupervised CIS 59.2/45.6/36.8 without post-processing; supervised methods 67-84 on DAVIS (e.g. MATNet 82.4, 3DC-Seg 84.3) — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- On camouflaged animals (MoCA) it beats supervised appearance-based methods, which the authors read as appearance bias in existing models — [Yang et al. 2021](https://arxiv.org/abs/2104.07658)
- Stated limitations: only 2 slots, so several independently moving objects merge into one layer; flow-only input fails when flow is uninformative (partly moving animal only partly segmented); fails with noisy flow (a swimmer's splash included in the mask) — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- Frame gaps used were ±1, ±2 frames of 24-30 fps video (±3, ±6 for FBMS to get enough motion) — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)

**Slot Attention (Locatello et al. 2020) and its reach**
- Slot attention was "demonstrated to be effective for learning object-centric representations on synthetic data, e.g. CLEVR"; IODINE, MONet, GENESIS, Slot Attention "have only shown applications for synthetic datasets" (as of 2021) — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)

**SAVi, Kipf et al. 2022 (ICLR), "Conditional object-centric learning from video"**
- Fully unsupervised methods "still fail to scale to diverse realistic data"; SAVi adds (1) optical-flow prediction as target and (2) conditioning the initial slots on first-frame cues (boxes or centre of mass) — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Unconditional FG-ARI: MOVi (simple CLEVR-like shapes) 78.2; MOVi++ (real backgrounds, scanned objects) 47.6 (SCALOR 22.7, SIMONe 32.7) — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Flow from an unsupervised estimator (SMURF) gave "virtually the same benefits" as simulator ground-truth flow; flow unnecessary on simple MOVi, but on MOVi++ "without access to optical flow (true or estimated) SAVi fails to learn meaningful object segmentations"; simply k-means-clustering the flow is insufficient — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Resolution 64x64 (MOVi/CATER) and 128x128 (MOVi++); 100k steps, batch 64, trained on 6-frame clips; TPU v3 — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Limitations: needs flow; only rigid objects, simple physics, all objects moving; "training solely with optical flow presents a challenge for static objects"; real video "still of significantly higher complexity ... bridging this gap is an open problem". Only qualitative real-world demo: unsupervised SAVi with RGB reconstruction on Sketchy robot-grasping videos, 11 slots — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Positive: generalizes to longer sequences than trained on (FG-ARI stable, even rising for unconditional models as time helps break symmetry), to new objects and backgrounds (<2% drop) — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)

**SAVi++, Elsayed et al. 2022 (NeurIPS), depth targets**
- Predicts depth (log(1+d), L2 loss); on Waymo uses sparse LiDAR depth projected to camera, missing pixels masked out; robust to 40 cm depth noise — [Elsayed et al. 2022](https://arxiv.org/html/2206.07764v2)
- Still conditioned on ground-truth first-frame boxes; MOVi-E FG-ARI 84.1 (SAVi 55.3), mIoU 47.1 (30.7); Waymo box mIoU 49.7% vs supervised 67.6% — [Elsayed et al. 2022](https://arxiv.org/html/2206.07764v2)
- Unconditional version: tracking "less consistent", slots sometimes explain background; CoM distance 6.9 vs SIMONe-with-depth 7.4 — [Elsayed et al. 2022](https://arxiv.org/html/2206.07764v2)
- Compute: ResNet-34 encoder + 4-layer transformer; 500k steps, batch 64; one MOVi dataset ~2 days on 8 TPUv4 chips — [Elsayed et al. 2022](https://arxiv.org/html/2206.07764v2)

**Bao et al. 2022 (CVPR), "Discovering objects that can move"**
- Simplify auto-encoder object discovery (slot style) and add a weak signal from generic motion segmentation masks; though the masks capture only a subset of moving objects, the model learns to segment both moving and static instances of movable object kinds; outperforms heuristic and learning baselines on real KITTI driving — [Bao et al. 2022, arXiv 2203.10159](https://arxiv.org/abs/2203.10159)
- On CATER, FG-ARI: Slot Attention 64.4 without motion masks, 83.1 with motion masks; their model 92.7 — [Bao et al. 2022 via supplementary, search summary](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Bao_Discovering_Objects_That_CVPR_2022_supplemental.pdf)
- Motion masks for KITTI come from the "Towards segmenting anything that moves" pipeline (a learned motion segmenter); noisy estimated motion segmentation limits performance — [Bao et al. code repo](https://github.com/zpbao/Discovery_Obj_Move); [supplementary](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Bao_Discovering_Objects_That_CVPR_2022_supplemental.pdf)

**Guess What Moves (Choudhury et al. 2022, BMVC)**
- Trains a single-image segmentation net to predict regions likely to contain simple motion patterns (flow used only as training target), so it then segments still images too; SOTA on video benchmarks such as DAVIS — [Choudhury et al. 2022](https://arxiv.org/abs/2205.07844)

### Inferences
- Common recipe that survives on real video: flow (or depth) as the *target*, a small network as the *student*, and the student generalizes beyond the noisy teacher (Pathak 13.1 -> 24.8 IoU; Bao: moving-only masks -> static instances too). This "motion teaches the still eye" structure fits the developmental story and the glasses agent.
- What the glasses agent cannot copy: RAFT/PWC-Net (supervised, synthetic-trained flow) — forbidden. It would need its own flow, e.g. classic Lucas-Kanade/Farneback-type flow or a self-supervised (photometric-loss) flow net trained on its own frames (ARFlow/SMURF are self-supervised examples, though SMURF/ARFlow normally start from synthetic pretraining — not verified here).
- At 4 fps, consecutive frames are 250 ms apart, versus 33-42 ms in the benchmark videos; Yang already had to use bigger gaps for slow FBMS videos. Large inter-frame displacement at 64x40 makes dense flow unreliable; fast hand/head motions will alias. Frame-difference after IMU compensation, or flow only within the fovea, is the realistic substitute.
- Slot models at 64x64 are within reach on one GPU (SAVi used 64x64, 100k steps, batch 64), but unconditional slot models on realistic scenes are weak (FG-ARI 47.6 on MOVi++); expect the agent to get foreground/background and "the one thing being moved", not a full multi-object parse.

Adopt (one line): motion-mask teacher -> single-frame student (Pathak/Bao/GWM style) with a 2-slot flow/difference grouping (Yang) as the teacher, both from scratch, using IMU-compensated frame differences instead of supervised flow.

### Gaps
- Exact Bao et al. KITTI numbers and the v2 DAVIS numbers for Guess What Moves were not retrieved.
- Slot Attention's own paper (Locatello 2020) numbers on CLEVR were not fetched; only secondhand characterization.
- Methods that reach the best real-video object discovery (DINOSAUR, VideoSAUR, many 2023-25 motion-grouping works) are widely reported to rely on DINO/DINOv2 pretrained features; I did not verify this in this session — the report writer should flag these as off-limits rather than cite numbers.
- No source found on how these methods behave on egocentric head-camera video specifically (as opposed to DAVIS/driving/synthetic).

## 2. Ego-motion compensation using known head motion (IMU)

### Takeaway
Separating self-motion from object motion is a recognized bottleneck: raw flow mixes camera rotation and translation, and removing rotation first helps learned motion segmentation (Right Spin, IJCV 2024). The glasses agent has an advantage most vision work lacks — it knows its own head rotation from the IMU — and IMU-aided independent-motion detection exists in robotics (Lobo et al. 2012), though no learned-from-scratch IMU+flow object discovery paper was found. Separately, ego-motion itself works as a free supervisory signal for learning features (Agrawal 2015; Jayaraman & Grauman 2015).

### Cited Findings
- "The Right Spin" (Bideau/Learned-Miller et al., IJCV 2024): coupled camera rotation and translation produce motion fields hard for a deep network to disentangle; they estimate rotation probabilistically from the flow, rectify the flow to remove it, then a CNN segments moving objects from the rotation-compensated field; improved results on DAVIS and MoCA — [arXiv 2203.00115](https://arxiv.org/abs/2203.00115); [IJCV](https://link.springer.com/10.1007/s11263-023-01859-x)
- Lobo et al. 2012: IMU-aided RGB-D independent motion segmentation; gyro-aided Lucas-Kanade tracking, then optical-flow inconsistency + background subtraction combined in a Bayesian model — [Lobo et al. 2012, MFI](https://ap.isr.uc.pt/wp-content/uploads/mrl_data/archive/MFI2012-JorgeLobo-0070.pdf)
- VM-MODNet uses vehicle-odometry ego-motion to inform moving-object segmentation and tolerates noisy ego-motion without depth — [arXiv 2104.10985](https://arxiv.org/pdf/2104.10985.pdf)
- Event-camera work uses IMU rotational velocity with normal flow to estimate camera motion and depth for motion segmentation — [arXiv 2507.14500](https://arxiv.org/pdf/2507.14500)
- Yang et al. note a line of work that highlights the independently moving object "by compensating for the background motion, either by registering consecutive frames, or explicitly estimating camera motion" — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- SAVi authors: with camera motion, flow acts as indirect supervision for foreground/background but not per-object segmentation — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Agrawal, Carreira & Malik 2015 "Learning to see by moving": egomotion (freely available to mobile agents) used as supervision; trained on KITTI and SF driving data with odometry; features compare favourably to class-label-supervised features on scene recognition, object recognition, visual odometry, and beat slow-feature-analysis pretraining — [arXiv 1505.01596](https://arxiv.org/pdf/1505.01596)
- Jayaraman & Grauman ICCV 2015: CNN trained so features transform equivariantly with ego-motion; unlabeled KITTI car video improved SUN 397-class scene recognition — [Jayaraman & Grauman 2015](https://www.cs.utexas.edu/~grauman/papers/jayaraman-iccv2015.pdf)

### Inferences
- Pure head rotation produces image motion that is (nearly) depth-independent, so with gyro readings the agent can predict and subtract the rotational component of image change; what remains after compensation = head translation parallax + things moving by themselves. On glasses, rotation dominates quick head movements, so a large part of self-caused motion is removable without any learned vision. Residual translation parallax makes near surfaces "move", a known false-positive source.
- Prediction error after IMU-conditioned prediction is a natural "the world did this, not me" signal — it matches the project's own-act vs world's-act marker and can serve as the motion teacher in section 1.
- IMU and camera timestamps must be synchronized; at 4 fps a 50 ms misalignment during a fast turn is a big error (engineering inference, not sourced).

Adopt (one line): learn a small forward model "frame_t + IMU rotation -> frame_t+1" and treat its residual blobs as candidate independently-moving objects; use ego-motion-equivariance as an auxiliary loss for the eye.

### Gaps
- No paper found that learns object discovery from scratch on egocentric head-camera video with IMU as input; this combination appears open.
- Quantitative numbers for Right Spin and Agrawal 2015 not retrieved.

## 3. Temporal slowness / same-object-over-time learning from a child's view

### Takeaway
Generic self-supervised learning on child headcam video (SAYCam) produces broad categories and rough object localization from scratch, but needed hundreds of hours, 224px frames, multi-day A100 training, and still reaches only ~65-70% of an ImageNet model and is "less object-centric". The simplest temporal objective (classify which ~5-minute episode a frame came from) with a MobileNetV2 already works, and language grounding (CVCL) reached 61.6% on 22 concepts from 61 hours.

### Cited Findings
**Orhan, Gupta & Lake 2020 (NeurIPS), "Self-supervised learning through the eyes of a child"**
- Data: SAYCam, ~500 h from three children (S 221 h, A 141 h, Y 137 h), recorded ~1-2 h/week from 6 to 32 months; 640x480, 25-30 fps; best model sampled 5 fps; frames resized to 256 short side, cropped 224x224 — [Orhan et al. 2020](https://ar5iv.labs.arxiv.org/html/2007.16189)
- Temporal classification: split the whole video into equal-length episodes; predict which episode a frame belongs to; best segment length 288 s (~5 min) — [Orhan et al. 2020](https://ar5iv.labs.arxiv.org/html/2007.16189)
- MobileNetV2 trained from scratch; temporal classification beat MoCo (static and temporal contrastive) in all conditions, sometimes beat the ImageNet baseline on the child-domain test; models from children A and Y generalized to child S's labelled frames (26 classes) — [Orhan et al. 2020](https://ar5iv.labs.arxiv.org/html/2007.16189)
- ImageNet linear top-1: TC-S 20.9%, TC-A 18.1%, TC-Y 17.6%, MoCo-V2-S 16.4%, random 1.2% — [Orhan et al. 2020](https://ar5iv.labs.arxiv.org/html/2007.16189)
- Units were weakly class-selective (distributed code); examples of selective features: carseat, computer, floor — [Orhan et al. 2020](https://ar5iv.labs.arxiv.org/html/2007.16189)
- Limitations: ~one week of visual experience spread over two years (two orders of magnitude short of a 2.5-year-old); video only, no embodiment/haptics; relies on unrealistic augmentations (colour distortion, grayscale) — [Orhan et al. 2020](https://ar5iv.labs.arxiv.org/html/2007.16189)

**Orhan & Lake 2024 (Nature Machine Intelligence), "Learning high-level visual representations from a child's perspective without strong inductive biases"**
- 472 h total (S 194, A 141, Y 137), 5 fps, ~9M frames, ~40 days of waking experience — [Orhan & Lake 2024, arXiv 2305.15372](https://arxiv.org/html/2305.15372)
- Models: ViT-S/16 (21M), ViT-B/16 (85M), ViT-L/16 (306M), ViT-B/14, ResNeXt-50 (25M); DINO best, then Mugs, then MAE — [Orhan & Lake 2024](https://arxiv.org/html/2305.15372)
- Compute: embedding models 4 days on 4 A100-80GB; VQGAN-GPT (730M) 4 days on 16 A100 — [Orhan & Lake 2024](https://arxiv.org/html/2305.15372)
- Average downstream performance relative to full-ImageNet DINO = 100: SAY 70.2, S 69.7, A 66.5, Y 64.5; ImageNet-10% 69.7; Kinetics-200h 74.5; Ego4D-200h 65.6; random 18.6 — [Orhan & Lake 2024](https://arxiv.org/html/2305.15372)
- Learned broad semantic categories and localized objects without labels, but "less object-centric" and more background-sensitive than ImageNet models; small objects often missed; generative models capture colour/texture/rough outline, not fine detail; results consistent across 3 children — [Orhan & Lake 2024](https://arxiv.org/abs/2305.15372); [HTML](https://arxiv.org/html/2305.15372)
- Stated limitations: passive learner, vision only, SGD, low-res/motion-blurred/low-light frames, data ~2 orders of magnitude below a child's — [Orhan & Lake 2024](https://arxiv.org/html/2305.15372)

**Vong, Wang, Orhan & Lake 2024 (Science), CVCL**
- 61 h from one child (6-25 months): ~600,000 frames paired with 37,500 transcribed utterances; contrastive vision-language model — [Vong et al. 2024 (PDF)](https://Gwern.net/doc/ai/nn/cnn/2024-vong.pdf); [Scientific American](https://www.scientificamerican.com/article/a-camera-wearing-baby-taught-an-ai-to-learn-words/)
- 61.6% classification on 22 concepts (chance 25%); CLIP 66.7%; strong on "sand", "car", near or below chance on "hand", "room"; novel referents 34.7%; input was transcripts, not audio — [PsyPost summary](https://www.psypost.org/ai-autonomously-learns-language-through-the-experience-of-a-single-child-in-groundbreaking-study/); [Scientific American](https://www.scientificamerican.com/article/a-camera-wearing-baby-taught-an-ai-to-learn-words/)
- Note: CVCL's vision encoder was pretrained with self-supervision on the same child's SAYCam video, per the Orhan lineage (not independently verified in this session).

**Bambach, Crandall, Smith & Yu 2018 (NeurIPS), "Toddler-inspired visual object learning"**
- Head cameras + eye trackers on toddlers and parents during toy play; CNNs trained on toddler views gave significantly better object models than adult egocentric views; toddler data combine many similar large, high-quality views with more numerous and diverse rare views — [Bambach et al. 2018](https://papers.nips.cc/paper/2018/hash/48ab2f9b45957ab574cf005eb8a76760-Abstract.html)

### Inferences
- Scale gap: SAYCam models used 224px, ~9M frames, 21-306M params, 4 days x 4 A100. The glasses agent at 64x40, 4 fps: 1 h awake = 14,400 frames; 8 h/day ≈ 115k frames/day; ~80 days to reach 9M frames. Its frames carry ~20x fewer pixels than 224x224, so ViT-scale models are neither needed nor affordable; a MobileNet-like CNN of ~1-3M params is the realistic class.
- The temporal-episode objective is cheap, label-free, and naturally fits a continuing life (episodes = minutes of its own day); it delivers scene/context categories more than object segmentation.
- Child-like views (Bambach) suggest the agent benefits when objects are held close and large in view — the wearer's hands bringing objects to the face is the high-value data.
- Being "less object-centric" is the known failure of passive temporal SSL on egocentric video; motion/interaction cues (sections 1, 4) are the missing ingredient.

Adopt (one line): temporal-slowness/episode prediction as the eye's background objective on its own day, with fovea crops of near, held objects weighted up.

### Gaps
- Exact Labeled-S and Toybox accuracies for Orhan 2020 are in figures only, not retrieved.
- No study found that runs SAYCam-type SSL at ~64px or 4 fps; low-resolution scaling behaviour is unknown.
- Bambach 2018 training used category labels (supervised CNN) per its design — not verified from full text; treat as data-quality evidence, not as a label-free method.

## 4. Interaction-based object discovery (poke, push, watch what moves)

### Takeaway
Robots have used their own actions to segment objects since the early 2000s: poke and see what moves together (Fitzpatrick & Metta, Cog). Interaction creates signals that would not otherwise exist and makes them predictable from action parameters (Bohg 2017). At scale, ~130K self-collected interactions supervised a ConvNet that beat ImageNet features on instance retrieval recall@1 by 3% (Pinto 2016).

### Cited Findings
- Fitzpatrick & Metta (Phil. Trans. R. Soc., 2003) "Grounding vision through experimental manipulation": robot Cog (upper-torso humanoid, two 6-DOF arms) taps/pokes objects and takes parts that move together as the object, still parts as background ("active segmentation"); also segmented a person's head with hair and face bound as one patch — [Fitzpatrick project page](https://people.csail.mit.edu/paulfitz/active-segmentation.shtml); [paper PDF](https://people.csail.mit.edu/paulfitz/pub/royal02grounding.pdf)
- Earlier versions "Better vision through manipulation" / "Early integration of vision and manipulation": simple poking and prodding facilitates object segmentation — [Fitzpatrick publications](https://people.csail.mit.edu/paulfitz/pub/ab02early.pdf)
- Pinto, Gandhi, Han, Park & Gupta 2016 (ECCV) "The curious robot": Baxter pushes, pokes, grasps and observes tabletop objects; >130K datapoints (40,287 grasps, 5,472 pushes, 1,372 tactile observations, 84,430 multi-view pairs) supervise a shared ConvNet; beats ImageNet network on instance retrieval recall@1 by 3% — [Pinto et al. 2016](https://arxiv.org/abs/1604.01360v2); [CMU RI](https://www.ri.cmu.edu/publications/the-curious-robot-learning-visual-representations-via-physical-interactions); [alphaXiv breakdown](https://alphaxiv.org/abs/1604.01360)
- Bohg et al. 2017 (IEEE T-RO) "Interactive perception": perception facilitated by interaction; interaction creates novel sensory signals, and regularities between sensory data and action parameters make interpretation easier — [Bohg et al. 2017](https://arxiv.org/abs/1604.03670)
- SAVi's only real-world demo was a robot grasping dataset (Sketchy), a constrained interaction domain — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)

### Inferences
- The glasses agent has no hand of its own; its "pokes" are (a) its own head movements (known, IMU) and (b) the wearer's/caregiver's hands moving objects in view. (a) gives parallax and self/world separation; (b) is a borrowed interaction — the moving hand plus the object that moves with it is exactly the Fitzpatrick signal, minus knowing the action parameters.
- A recurring hand in view is both the best teacher (it moves objects) and the biggest distractor (it is the most frequent mover; Orhan-style models and CVCL did poorly on "hand"). The agent will likely discover "hand" first as the dominant motion object; a separate hand slot or "always present mover" status may be needed so objects are segmented as "what the hand carries".
- If the agent can act on a screen/display (the project's device line), screen elements that change in response to its own act are a true interaction signal with known action parameters — closest to Fitzpatrick/Bohg.

Adopt (one line): segment as "what moves with the hand but is not the hand", and treat own head turns as cheap pokes whose predicted image change is subtracted.

### Gaps
- No quantitative segmentation numbers were retrieved for Fitzpatrick & Metta.
- No source found on interaction-based object discovery from a wearer's (not the agent's own) hand on head-mounted cameras without pretrained hand detectors.

## 5. Small-data / low-resolution regimes

### Takeaway
Evidence for object discovery at tens of thousands of 64px frames is thin, but several facts set realistic expectations: slot models are routinely trained at 64x64 (SAVi), compact motion-grouping nets are ~5M params and fast, noisy motion pseudo-labels are tolerated, and performance scales roughly log-linearly with frames — so a few days of glasses frames buys a crude but real foreground/background and "moving thing" detector, not category-level object recognition.

### Cited Findings
- SAVi trains at 64x64 (MOVi/CATER) and 128x128 (MOVi++), 6-frame clips, 100k steps, batch 64 — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- Motion-grouping model 4.77M params at 128x224, >80 fps; 300k iterations — [Yang et al. 2021](https://arxiv.org/pdf/2104.07658)
- Pathak: representation quality rises roughly logarithmically with training frames (shown from ~10^5 to ~10^7 frames); noisy masks tolerated; in the 150-labelled-image setting, freezing lower layers was best — [Pathak et al. 2017](https://arxiv.org/pdf/1612.06370)
- SAVi: flow is "unnecessary for the simpler MOVi dataset" but essential for visually complex MOVi++ — i.e. with simple visuals, RGB reconstruction alone can find objects — [Kipf et al. 2022](https://arxiv.org/pdf/2111.12594)
- SAYCam scale (for contrast): 9M frames, 21-306M param models, 4 days x 4 A100 for ~70% of ImageNet quality — [Orhan & Lake 2024](https://arxiv.org/html/2305.15372)
- CVCL: 600K frames over 61 h sufficed for 61.6% on 22 concepts, with a language channel — [Vong et al. 2024 via Scientific American](https://www.scientificamerican.com/article/a-camera-wearing-baby-taught-an-ai-to-learn-words/)
- Pinto 2016: ~130K interaction datapoints were enough to train a useful ConvNet representation — [Pinto et al. 2016](https://arxiv.org/abs/1604.01360v2)

### Inferences
- Realistic for the glasses agent (from scratch, 64x40 + 64x64 fovea, 4 fps, nightly GPU): (1) IMU-compensated change detection and a 2-slot "mover vs background" grouping within the first days; (2) a single-frame student that predicts likely movers from appearance after ~10^5-10^6 frames (weeks); (3) temporal-episode embedding clustering places/contexts. Unrealistic: multi-object slot parses of cluttered rooms, fine category recognition, or anything matching DINO-based results.
- Main failure modes to expect: hand dominates as "the object"; static objects never discovered unless they were once moved; 4 fps aliasing of fast motion; low light and motion blur (also listed for SAYCam); merging several movers into one slot; background parallax from head translation counted as object motion.
- Nightly budget fits: models of 1-5M params at 64px with batch 64 for ~10^4-10^5 steps per night are in the same class as SAVi/Yang training runs scaled down (inference from the cited configs, not measured).

Adopt (one line): start with motion/IMU-residual teacher + small CNN student + slowness objective; measure success as the student's IoU against its own motion masks on held-out days, and as whether it finds objects when they are still.

### Gaps
- No published object-discovery result was found for datasets of ~10^4-10^5 real egocentric frames at ≤64px; the regime is essentially unstudied.
- No source quantified how frame rate (e.g. 4 fps vs 30 fps) affects self-supervised motion grouping.
- Not verified: which recent real-video object-centric methods are DINO-free; the report should treat state-of-the-art real-video object discovery as mostly dependent on pretrained features unless shown otherwise.
