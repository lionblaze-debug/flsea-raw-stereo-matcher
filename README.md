# FLSea Raw Stereo Matcher

![Calibrated raw stereo prediction example](assets/cover.png)

*Representative `ace02` prediction on `canyon2`, frame 13782:
Scaled AbsRel 0.353 and SIFT endpoint median 1.92 px. Panels show raw
left/right RGB, GT depth, prediction, and relative error.*

Research snapshot of the calibrated raw-stereo line developed on
FLSea-Stereo. This is a separate repository from the P8
monocular-temporal geometry line because it uses different inputs,
network architecture, losses, and protocols.

This is a source and result archive. It does not include FLSea,
generated manifests, checkpoints, or Slurm logs.

## What This Method Is

The model consumes a synchronized left/right raw RGB pair. Each camera
is independently undistorted, resized to `640 × 360` (宽 × 高), and normalized.
The network has independent left and right encoders and predicts depth
through a calibrated inverse-depth cost volume.

Core properties:

- 64 inverse-depth bins from `0.5 m` to `12.0 m`;
- independent left and right feature encoders;
- calibrated cross-camera warping using the stereo transform;
- two cost channels: normalized feature cost and RGB cost;
- a 3D CNN over the cost volume;
- soft-argmin inverse-depth output and entropy;
- bidirectional L/R predictions for cycle visibility;
- from-scratch training with no external pretraining.

The model is a stereo-pair model. It has no PoseNet and does not consume
temporal source frames. `source_frames` in a manifest do not enter the
network.

## Training Signals

`scripts/train_raw_separate_stereo_matcher.py` combines:

- geometrically filtered SIFT anchors;
- anchor depth and anchor cross-entropy losses;
- left/right photometric and soft-census supervision;
- bidirectional cycle visibility;
- smoothness regularization;
- contrastive cost-volume supervision.

The balanced within-scene experiment uses a two-stage recipe:

1. train a shared stage1 checkpoint for 400 steps;
2. continue for 1000 steps under the selected loss arm.

The final dense arm is `tracked_w075`. Earlier 200-step screens are
archived in `configs/within3_balanced.json`.

## Repository Layout

```text
arc_depth/                 raw stereo, calibrated cost volume, shared utilities
scripts/                   training, evaluation, visibility, and cross-line audits
configs/within3_balanced.json
configs/paths.env.example
assets/                    cover image and representative example gallery
docs/                      method, failures, results, and framework audits
results/                   compact final JSON summaries
data/                      expected external data and manifest layout
```

## Main Results

Balanced within-scene temporal protocol, final valid test manifests,
macro over three scenes and three seeds:

| Metric | original `baseline` | `baseline_long` | `ace02` | final `tracked_w075` |
| --- | ---: | ---: | ---: | ---: |
| `dense_score_clean` | 0.29358 | 0.28926 | 0.29741 | **0.28061** |
| `visible_smooth_abs_rel` | 0.15807 | 0.15415 | 0.16704 | **0.14382** |
| `visible_boundary_abs_rel` | 0.18335 | 0.17913 | 0.18703 | **0.17157** |
| `occluded_boundary_abs_rel` | 0.28241 | 0.27119 | 0.27610 | **0.26170** |
| `endpoint_error_median_px` | 2.14984 | **2.14050** | **1.96412** | 2.14458 |
| `boundary_endpoint_error_median_px` | 2.20714 | 2.18544 | **2.03386** | 2.18085 |

**指标归属（不可跨臂拼接引用）**：`tracked_w075` 是最终稠密深度臂，上表中
`dense_score_clean` 与各 AbsRel 边界指标以它为准；`ace02` 是端点重投影中位误差
（endpoint median）专项臂，1.96412 / 2.03386 px 两个端点指标只属于 `ace02`，
不是同一个模型同时取得的成绩。对外汇报时稠密指标与端点指标须分别标注对应臂。

The final pair-only dense method is `tracked_w075`. `ace02` remains
the endpoint-median specialist. Intermediate dense/endpoint arms and
stronger visibility weighting did not pass the pre-registered Pareto
gates.

### Longer-Budget Dense Reference

The original 200-step continuation was under-trained. Extending the
same baseline loss to 1000 continuation steps across all three seeds
and scenes improves:

```text
dense_score_clean:       0.29358 -> 0.28926
visible boundary AbsRel: 0.18335 -> 0.17913
occluded boundary AbsRel: 0.28241 -> 0.27119
endpoint hit@5:          0.94108 -> 0.95231
```

`baseline_long` is now the dense raw-stereo reference, while `ace02`
remains the endpoint/occlusion specialist. See
`docs/RAW_WITHIN3_LONG_BUDGET_20261222.md`.

### Training-Only Tracked Stereo Hints

The final recipe uses bidirectional SIFT matches between a target left
frame and neighboring left frames, target semi-dense stereo depth at
matched points, uniform weights, no PnP/source-cycle filtering, and a
frame-centered log-depth loss with weight `0.75`. Inference remains
pair-only and unchanged. Across three seeds and scenes:

```text
dense_score_clean:       0.28926 -> 0.28061
scaled AbsRel:           0.62211 -> 0.60334
visible boundary AbsRel: 0.17913 -> 0.17157
occluded boundary AbsRel:0.27119 -> 0.26170
endpoint hit@5:          0.95231 -> 0.96074
```

The final arm beats old validated `w050` on dense, scaled, all three
boundary AbsRel metrics, AUROC, texture leak, and endpoint hit@5 in
9/9 scene-seed pairs. Endpoint median is the known small tradeoff. See
`docs/TRACKED_W075_FINAL_20261223.md`.

A follow-up isolation removed PnP and source-depth cycle validation
while retaining all temporally matched SIFT candidates. The
unvalidated variant reached dense score `0.27998` versus `0.28101`
for the validated cache on seed `20261219`, and was slightly better
on visible and occluded boundaries in all three scenes. The evidence
therefore supports sparse stereo-hint supervision, not cross-frame
PnP validation as the source of the gain. See
`docs/UNVALIDATED_HINT_ABLATION_20261223.md`.

A static-random control sampled the same number of target-frame
semi-dense stereo pixels with uniform weights and no temporal
matching. It recovered most of the gain over baseline, while tracked
SIFT selection retained a small consistent increment on dense,
visible-boundary, and occluded-boundary metrics in three scenes. See
`docs/STATIC_RANDOM_HINT_ABLATION_20261223.md`.

The simplified unvalidated arm was replicated across all three seeds
and improves over `baseline_long` on dense, scaled, visible-boundary,
occluded-boundary, AUROC, and endpoint hit@5 metrics in 9/9
scene-seed pairs. Relative to validated `temporal_w050`, it improves
AbsRel and endpoint median but loses on texture leak, boundary AUROC,
and endpoint hit@5 at weight `0.50`. Increasing the same unvalidated
hint objective to weight `0.75` removes that structural tradeoff and
becomes `tracked_w075`, the final method. See
`docs/UNVALIDATED_HINT_THREE_SEED_20261223.md`.

### Bilateral Hint Gap

Right-view hints were audited on RGT GT (Spearman `0.9606`, affine
AbsRel `0.0259`) and trained symmetrically. At matched total hint
weight `0.75`, left `0.75` beat left `0.50 + right 0.25` on dense,
boundary, AUROC, texture leak, and endpoint hit@5. Right hints are
valid but lower-value per unit weight and are excluded from the final
budget allocation. See `docs/BILATERAL_HINT_GAP_20261223.md`.

## ONNX Export

The canonical `tracked_w075` seed20261219 checkpoint is exported to
`onnx/tracked_w075_seed20261219_depth.onnx`:

- inputs: left/right RGB `[1, 3, 360, 640]`, calibrated `left_k` and
  `right_k` `[1, 3, 3]`, and `transform [1, 4, 4]` in meters;
- preprocessing: undistort/rectify, resize to `640x360`, then
  independently per-channel normalize each image using its 1st and
  99th percentiles;
- outputs: `depth` and `entropy`, both `[1, 1, 360, 640]`, float32;
- depth range `[0.5, 12.0]` meters;
- opset 17, single self-contained file (about 26.3 MiB);
- ONNX Runtime `CPUExecutionProvider` verification against PyTorch:
  mean depth error `6.60e-5 m`, maximum `2.47 mm`.

See `docs/ONNX_EXPORT.md` and the adjacent `.metadata.json`.

### Cross-Scene LOSO3 Result

On the clean three-fold LOSO3 protocol with two seeds, yielding six
held-out fold-seed pairs over `rock_garden2`, `canyon2`, and `canyon1`,
`tracked_w075` beats `baseline_long`:

```text
dense_score_clean:       0.28548 -> 0.27736
scaled AbsRel:           0.66049 -> 0.63604
visible boundary AbsRel: 0.17797 -> 0.17037
occluded boundary AbsRel:0.30561 -> 0.29543
endpoint hit@5:          0.94559 -> 0.94986
```

Dense, scaled, smooth, visible-boundary, occluded-boundary,
projectable-boundary, and texture-leak gains are positive on 6/6
held-out pairs. It beats old validated `w050` on the primary dense and
boundary AbsRel metrics in 5/6 pairs. See
`docs/TRACKED_W075_FINAL_20261223.md`.

### External SQUID Stress Test

The FLSea-trained checkpoints were evaluated zero-shot on the SQUID
underwater stereo dataset with preserve-aspect resizing, 50 valid
synchronized pairs, and three seeds. The FLSea gain does not transfer:

| Metric | `baseline_long` | `w050` | `tracked_w075` |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | **0.60797** | 0.62882 | 0.63015 |
| `scaled_abs_rel` | **0.45057** | 0.46752 | 0.46929 |
| `visible_boundary_abs_rel` | **0.49726** | 0.51801 | 0.51998 |
| `texture_leak` | **0.80423** | 0.82496 | 0.83461 |

The regression increases monotonically with tracked-hint weight. A
static-random hint control also regresses, so the external penalty is
associated with FLSea sparse-hint supervision in general rather than
tracked SIFT selection alone. SQUID is therefore reported as a
domain-transfer limitation, not as cross-dataset evidence for the
final method. See `docs/SQUID_EXTERNAL_STRESS_TEST_20261223.md`.

### GT-Free SQUID Adaptation Screen

A short self-supervised adaptation screen tested whether target-domain
signals can recover external performance. Dense photo/census/cycle
adaptation failed and increased texture leak. Adding calibrated
SIFT anchors derived only from SQUID RGB pairs and camera calibration
reversed the direction in a single-seed, four-fold
leave-one-scene-out screen:

| Metric at step 25 | Baseline 0 -> 25 | w075 0 -> 25 |
| --- | ---: | ---: |
| four-fold macro scaled AbsRel | 0.38722 -> **0.37963** | 0.39581 -> **0.38885** |
| visible boundary AbsRel | 0.41056 -> **0.40093** | 0.42009 -> **0.41181** |
| texture leak | 0.75951 -> **0.74507** | 0.78302 -> **0.76072** |

Both models improve on 4/4 held-out scenes for dense score, scaled
AbsRel, and boundary metrics. The adapted baseline remains better than
adapted w075, so this does not reverse the relative FLSea ranking.
See `docs/SQUID_SELF_SUPERVISED_ADAPT_20261224.md`.

### Clean `ace00` Re-Screen

The hard-bin anchor-CE-off arm (`ace00`) was re-tested on the clean
balanced within-scene protocol. It is the strongest median-endpoint
arm:

```text
ace00 endpoint median: 1.73462 px
ace02 endpoint median: 1.96412 px
baseline endpoint median: 2.14984 px
```

It wins the endpoint median in 9/9 scene-seed pairs against both
reference arms, but worsens dense score, smooth/visible boundary
error, and texture leak. It remains an endpoint specialist, not a
dense boundary method. See
`docs/ACE00_CLEAN_BALANCED_20261222.md`.

In the frozen cross-line audit, the raw matcher's SIFT endpoint median
was `1.987 px` versus P8's `4.553 px`, while P8 was much stronger on
dense depth. Direct dense or endpoint fusion degraded the better model.

The dense-gap diagnosis is documented in
`docs/BINOCULAR_DENSE_GAP_DIAGNOSIS_20261222.md`. The current raw
matcher is a 0.16M-parameter pair-only model trained for 600 steps,
whereas P8 is a 26.19M-parameter temporal system with sparse stereo
supervision. Existing cost-volume audits also show that directional
boundary evidence is already lost upstream before output aggregation.

A zero-training incrementality audit tested whether raw entropy, peak
confidence, cycle error, P8-aligned raw disagreement, and raw gradient
improve prediction of P8 boundary compression beyond P8 gradient and
texture. The cross-scene frame-macro AUROC changed by at most `+0.00042`
for all boundaries and was negative on visible boundaries. Structural
fusion of the current raw evidence into P8 therefore lacks an
information basis and was not trained. See
`docs/STEREO_PRIOR_FOR_P8_20261222.md`.

## Example Predictions

The cover image is one of six representative examples in
`assets/examples/`. Each figure contains raw left/right RGB, GT depth,
prediction, relative error, dense scaled AbsRel, and SIFT endpoint
metrics. The complete candidate set and exact values are recorded in
`assets/examples/metadata.json`.

## Scope And Limitations

- The method does not solve dense boundary smoothing/compression.
- Stronger cycle-visibility weighting degraded dense metrics.
- Output-space fusion with P8 failed for both dense and endpoint
  metrics.
- The final three-seed main robustness table and two-seed LOSO3 table
  both use `tracked_w075`; inference remains pair-only.
- The FLSea-trained `tracked_w075` does not generalize zero-shot to
  SQUID; `baseline_long` remains stronger on the external dataset.
- GT-free SQUID SIFT-anchor adaptation improves both checkpoints, but
  remains a single-seed screening result and does not close the
  `w075`-versus-baseline gap.
- The repository preserves identified framework issues in the audit
  reports; read `docs/FRAMEWORK_INTERNAL_AUDIT_20261221.md` before
  interpreting comparisons.

## Start Here

- Method: `docs/METHOD.md`
- Reproduction: `docs/REPRODUCIBILITY.md`
- Negative results: `docs/EXPERIMENTS_AND_FAILURES.md`
- Balanced results: `docs/WITHIN3_BALANCED_20261221.md`
- Cross-line audit:
  `docs/CROSSLINE_COMPLEMENTARITY_20261221.md`

