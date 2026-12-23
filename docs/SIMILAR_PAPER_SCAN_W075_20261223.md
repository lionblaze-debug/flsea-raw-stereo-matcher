# Similar-Paper Scan for Final `tracked_w075` Method

Date: 2026-12-23

## Final Method Being Scanned

The final method trains a from-scratch calibrated raw-stereo matcher
with:

1. bidirectional SIFT matches between a target left frame and
   neighboring left frames;
2. target semi-dense stereo depth sampled at the matched points;
3. uniform weights and at most 512 sparse points per frame;
4. a frame-centered log-depth smooth-L1 objective with weight `0.75`;
5. no PnP/source-cycle filtering, no external teacher, no external
   pretraining, and no extra inference input.

Inference uses only the target left/right pair.

## Search Scope

Sources: arXiv, Crossref, Semantic Scholar, CVF Open Access,
proceedings metadata, and public code for SAFT.

Representative queries:

- sparse depth hints + self-supervised stereo;
- semi-supervised stereo + sparse depth;
- pseudo depth + stereo self-training;
- self-distillation / teacher-student stereo depth;
- keypoint-guided self-supervised depth;
- stereo video + unsupervised flow/depth;
- spatiotemporal loss + underwater stereo;
- uncertainty pseudo-label + stereo matching.

No exact paper was found that combines all elements of `tracked_w075`.
This does not establish exhaustive priority; it establishes the papers
that must be cited and differentiated.

## Most Similar Works

### Tier 1: Direct threats to broad novelty claims

| Work | Shared mechanism | Key difference | Threat |
| --- | --- | --- | --- |
| **Flow2Stereo**, Liu et al., CVPR 2020, arXiv:2004.02138, DOI 10.1109/CVPR42600.2020.00668 | Uses stereoscopic videos for self-supervised training and a single network for correspondence; stereo inference uses a stereo image pair. | Uses dense optical-flow/stereo geometric consistency and two-stage teacher-student proxy tasks, not sparse tracked SIFT points or target semi-dense stereo-depth hints. | **High** to "stereo videos only at training, pair inference" novelty. |
| **Stereo Matching by Self-supervision of Multiscopic Vision**, Yuan et al., IROS 2021, arXiv:2104.04170, DOI 10.1109/IROS51168.2021.9636616 | Uses three aligned images during training and only two stereo images at inference; explicitly improves occlusions with the extra view. | Uses a synchronized multiscopic rig with dense cross-photometric and uncertainty-aware mutual supervision, not temporal neighbor frames or sparse keypoint hints. | **High** to training-time extra-view supervision. |
| **Towards Keypoint Guided Self-Supervised Depth Estimation**, Bartol et al., VISIGRAPP 2020, arXiv:2011.03091, DOI 10.5220/0009190005830589 | Uses SIFT keypoint selectivity as a self-supervision clue; gradients are focused on distinctive keypoints. | Monocular video depth/pose with keypoint-descriptor reprojection; no stereo cost volume, semi-dense stereo targets, or pair-only stereo inference. | Medium-high to "keypoint-guided self-supervision" novelty. |
| **SAFT: Real-Time Tracking and Mapping With Self-Supervised Robust Stereo Matching for Underwater Vehicles**, Cao et al., IEEE TNNLS 2026 (online 2025), DOI 10.1109/TNNLS.2025.3618666 | Underwater self-supervised stereo; explicit spatial + temporal self-supervised loss; stereo network inference is pair-based. | Public code uses SceneFlow supervised pretraining followed by KITTI self-supervised fine-tuning, dense photometric reprojection, and a PoseNet. It does not use sparse tracked stereo hints or a strict from-scratch protocol. | **Very high** to underwater + spatiotemporal self-supervised stereo claims. |
| **Self-Supervised Monocular Depth Hints**, Watson et al., ICCV 2019, arXiv:1909.09051, DOI 10.1109/ICCV.2019.00225 | Uses classical stereo estimates as sometimes-wrong training hints. | Dense SGM hints for monocular depth selected by reprojection quality; no temporal keypoints, no stereo cost-volume network, no underwater setting. | **High** to "stereo hints" novelty. |
| **DualNet: Robust Self-Supervised Stereo Matching with Pseudo-Label Supervision**, Wang et al., AAAI 2025, DOI 10.1609/aaai.v39i8.32882 | Self-supervised teacher produces geometrically constrained pseudo labels that supervise a stronger student stereo model. | Dense teacher-student pseudo-label training rather than sparse tracked hints from semi-dense stereo depth; no temporal neighbor-frame selection. | Medium-high to self-distillation/pseudo-label novelty. |
| **BRD-Stereo: Bilateral Reliability Distillation for Lightweight Zero-Shot Stereo Matching**, Zhang and Yao, Symmetry 2026, DOI 10.3390/sym18111819 | Lightweight stereo student adds boundary/occlusion-aware reliability when distilling stereo knowledge. | Requires a pretrained stereo foundation teacher and teacher pseudo labels; not strict self-supervised training from scratch and has no temporal sparse hints. | High to boundary/occlusion distillation claims, lower to exact setting. |
| **AquaStereo: Enabling Underwater Stereo Matching via Depth-Conditioned Diffusion and Geometry Self-Distillation**, Wei et al., ECCV 2026, arXiv:2607.04303, DOI 10.1007/978-3-032-37232-1_4 | Underwater stereo, self-distillation, and video-backbone temporal feature modeling. | Uses diffusion-generated underwater pairs, a frozen terrestrial teacher, DINOv2/foundation stereo pseudo-disparities, and learnable perception frames; not from-scratch strict self-supervision. | High for underwater stereo positioning. |

### Tier 2: Broad prior art and adjacent settings

- **UnOS**, Wang et al., CVPR 2019, DOI 10.1109/CVPR.2019.00826, and
  **Feature-Level Collaboration**, Chi et al., CVPR 2021, DOI
  10.1109/CVPR46437.2021.00249: joint unsupervised optical flow,
  stereo depth, and camera motion from stereo video.
- **Monodepth2**, Godard et al., ICCV 2019, arXiv:1806.01260; **D3VO**,
  Yang et al., CVPR 2020, arXiv:2003.01060; and **Learn Stereo, Infer
  Mono**, Goldman et al., CVPRW 2019, arXiv:1905.00401: broad
  asymmetric training/inference and multi-view supervision.
- **Web Stereo Video Supervision**, Wang et al., 3DV 2019,
  arXiv:1904.11112: stereo videos generate training supervision for
  depth.
- **Digging Into Uncertainty-Based Pseudo-Label for Robust Stereo
  Matching**, Shen et al., TPAMI 2023, arXiv:2307.16509: uncertainty
  filtering creates sparse reliable pseudo-labels for stereo domain
  adaptation, but uses a pretrained supervised stereo model.
- **Self-supervised Multi-view Stereo via Inter and Intra Network
  Pseudo Depth**, Qiu et al., ACM MM 2022, DOI
  10.1145/3503161.3548212; and **Self-Supervised Multi-View Stereo
  with Adaptive Depth Priors**, Xiang and Yin, ICIP 2024, DOI
  10.1109/ICIP51287.2024.10648017: pseudo-depth supervision in
  multi-view stereo.
- **Self-Supervised Monocular Depth Underwater**, Amitai et al., ICRA
  2023, arXiv:2210.03206; **WaterMono**, Ding et al., arXiv:2406.13344;
  **StereoAdapter / StereoAdapter-2**, arXiv:2509.16415 and
  arXiv:2602.16915; and **Dense Geometry Supervision for Underwater
  Depth Estimation**, arXiv:2504.18233: underwater domain baselines
  and multi-view-generated supervision.
- **Active Stereo in the Wild**, arXiv:2406.04345; **Multi-View Guided
  Multi-View Stereo**, arXiv:2210.11467; and **Sparse Depth-Guided
  Attention**, arXiv:2303.15840: sparse depth hints used by a model or
  cost volume, often from a sensing device rather than training-only
  self-supervision.

## Novelty Verdict

### Claims no longer defensible

- "First to use extra views/video only during training while stereo
  inference uses one pair." Covered by Flow2Stereo and Multiscopic.
- "First keypoint-guided self-supervised depth." Covered by Bartol et
  al. 2020.
- "First classical stereo hints for self-supervised depth." Covered by
  Depth Hints.
- "First self-supervised stereo self-distillation or pseudo-label
  supervision." Covered by DualNet and uncertainty pseudo-label work.
- "First underwater self-supervised spatiotemporal stereo." SAFT is
  already very close, and AquaStereo is a newer underwater
  self-distillation competitor.

### Narrow claim that still survives

> A strictly teacher-free, pretraining-free, from-scratch,
> self-supervised calibrated stereo method in which temporally
> matchable SIFT keypoints select sparse target semi-dense stereo
> depth hints for a frame-centered relative-depth objective, while
> inference remains a single stereo pair with no pose, flow, temporal
> state, or foundation model.

No exact direct match was found for this full combination. However,
every major component has a close prior work, so this is an incremental
composition rather than a new training paradigm.

## Positioning Recommendation

1. Use "teacher-free / pretraining-free training-only sparse stereo
   hints" as the central distinction.
2. Cite and directly compare against Flow2Stereo, Multiscopic,
   Keypoint-Guided Depth, Depth Hints, SAFT, DualNet, BRD-Stereo, and
   AquaStereo.
3. Do not claim novelty for temporal consistency, keypoints,
   self-distillation, classical stereo hints, or underwater stereo in
   isolation.
4. For a strong venue, the main defense is not method complexity but
   the strict setting plus evidence: from-scratch with no external
   teacher, pair-only inference, clean scene-isolated LOSO3, three-seed
   robustness, and the completed negative-control chain.
5. A second underwater dataset would strengthen the paper more than
   another small module, because it directly tests whether the result
   is FLSea-specific.
