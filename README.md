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
is independently undistorted, resized to `360 x 640`, and normalized.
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
2. continue for 200 steps under a selected loss arm.

The main arms are `baseline` and `ace02`. Exact archived settings are
in `configs/within3_balanced.json` and the `scripts/*within3*` entry
points.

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

| Metric | original `baseline` | `ace02` | final `temporal_w050` |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | 0.29358 | 0.29741 | **0.28412** |
| `visible_smooth_abs_rel` | 0.15807 | 0.16704 | **0.14720** |
| `visible_boundary_abs_rel` | 0.18335 | 0.18703 | **0.17486** |
| `occluded_boundary_abs_rel` | 0.28241 | 0.27610 | **0.26605** |
| `endpoint_error_median_px` | 2.14984 | **1.96412** | 2.14428 |
| `boundary_endpoint_error_median_px` | 2.20714 | **2.03386** | 2.18119 |

The final pair-only dense method is `temporal_w050`. `ace02` remains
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

### Training-Only Track-Depth Supervision

The training loop can borrow the P8 temporal-track cache as a
scale-free supervised loss. The inference network remains pair-only and
unchanged. The final promoted recipe uses `temporal_track_weight=0.50`
and improves over `baseline_long` across three seeds and scenes:

```text
dense_score_clean:       0.28926 -> 0.28412
scaled AbsRel:           0.62211 -> 0.61028
visible boundary AbsRel: 0.17913 -> 0.17486
occluded boundary AbsRel:0.27119 -> 0.26605
endpoint hit@5:          0.95231 -> 0.95838
```

All three scenes improve on dense, visible-boundary, and
occluded-boundary metrics. Wrong-frame and spatial-shuffle controls
show that spatially coherent track-depth structure is the key source;
exact same-frame temporal correspondence is not required.
`baseline_long_temporal_w050` is the final pair-only dense method. See
`docs/TEMPORAL_MECHANISM_CONTROLS_20261222.md`.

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
and endpoint hit@5. The validated arm therefore remains the final
structural-fidelity checkpoint. See
`docs/UNVALIDATED_HINT_THREE_SEED_20261223.md`.

### Cross-Scene LOSO3 Result

On the clean three-fold LOSO3 protocol with two seeds, yielding six
held-out fold-seed pairs over `rock_garden2`, `canyon2`, and `canyon1`,
`temporal_w050` beats `baseline_long`:

```text
dense_score_clean:       0.28548 -> 0.27984
scaled AbsRel:           0.66049 -> 0.64409
visible boundary AbsRel: 0.17797 -> 0.17289
occluded boundary AbsRel:0.30561 -> 0.29892
endpoint hit@5:          0.94559 -> 0.95024
```

Dense, visible-boundary, occluded-boundary, projectable-boundary, and
endpoint hit@5 gains are positive on 6/6 held-out pairs. Endpoint
median changes by a small `+0.00428 px`. See
`docs/RAW_LOSO3_TWOSEED_20261223.md`.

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
- The three-seed main robustness table uses a within-scene temporal
  split. The scene-isolated LOSO3 table uses two seeds across all
  three folds.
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

