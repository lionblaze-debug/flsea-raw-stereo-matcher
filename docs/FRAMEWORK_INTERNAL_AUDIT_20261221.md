# Internal Framework Audit

Date: 2026-12-21

## 1. Four-Fold Protocol Trains on Only Two Scenes

The current four-fold protocol is not standard leave-one-scene-out. Each fold
holds out one validation scene and a separate test scene, leaving only two
training scenes:

| Fold | Train scenes | Validation scene | Test scene |
| --- | --- | --- | --- |
| 0 | canyon1, rock_garden1 | rock_garden2 | canyon2 |
| 1 | canyon1, rock_garden2 | canyon2 | rock_garden1 |
| 2 | canyon2, rock_garden1 | canyon1 | rock_garden2 |
| 3 | canyon2, rock_garden2 | rock_garden1 | canyon1 |

Implications:

- The model sees only 50% of the available scenes during training.
- Checkpoint selection and final test use different unseen scenes in each fold.
- This is a deliberately harsh stress test, not the common three-scene-train,
  one-scene-test split.
- It increases cross-fold variance and reduces available domain diversity.
- A standard four-fold LOSO design would train on three scenes and split the
  held-out scene temporally into validation and test, or evaluate both on the
  same held-out scene.
- If the current cyclic protocol is kept, it should be named a
  **two-scene-train / one-scene-val / one-scene-test cyclic protocol** and
  reported as a stricter stress test, not as standard four-fold LOSO.

No scene/frame leakage was found: across all folds, train target/source frames
have zero overlap with validation or test frames.

## 2. Dense Evaluation Is Filtered by SIFT Success

`prepare_raw_frames` skips a frame when raw or geometrically filtered SIFT
matches are below `min_points`, before it reaches the `include_gt` branch.
This means dense evaluation only runs on frames with enough SIFT anchors,
even though dense GT evaluation does not require SIFT matches.

Final `ace02` held-out test frame counts out of 32 requested per fold:

```text
fold0  32 / 32
fold1  31 / 32
fold2  32 / 32
fold3  28 / 32
```

This excludes 4/32 test frames on fold3 (12.5%) and biases dense metrics
toward textured frames with successful SIFT matching. Dense GT evaluation
should load all requested frames; SIFT filtering should only restrict the
endpoint-anchor subset.

## 3. Dense Metrics Ignore Absolute Metric Scale

`evaluate_clean_matcher` scales every predicted depth map by
`median(gt / prediction)` before computing:

- `scaled_abs_rel`
- visible smooth AbsRel
- visible/occluded/projectable boundary AbsRel

This removes any global metric-depth bias. Endpoint metrics are unscaled and
partially expose scale error, but dense tables alone cannot establish metric
accuracy. Report unscaled dense AbsRel and a separate scale ratio alongside
the scaled metrics.

## 4. Checkpoint Selection Does Not Match the Evaluation Objective

Checkpoint selection uses:

```text
dense_score_clean =
    visible_boundary_abs_rel
    + 0.25 * (1 - visible_boundary_gradient_auroc)
```

This score:

- ignores occluded-boundary AbsRel;
- ignores endpoint reprojection error and hit@5;
- ignores smooth-region and global AbsRel;
- weights AbsRel and AUROC using an arbitrary `0.25` coefficient.

The selected checkpoint therefore need not be best for occlusion, endpoint
geometry, or overall self-supervised quality. A multi-metric selection rule
or fixed-step comparison should be used for final paper results.

## 5. Camera Matrix Scaling Is Inconsistent

The training/loss/triangulation path uses simple row scaling:

```text
fx' = fx * scale_x, cx' = cx * scale_x
```

while visibility/evaluation masks use `scaled_camera_matrix`, which applies
the OpenCV half-pixel resize convention:

```text
cx' = (cx + 0.5) * scale_x - 0.5
```

At `640x360` the difference is `0.25 px` in both principal-point coordinates.
The effect on a planar stereo projection is small (median `< 0.02 px`), so it
does not invalidate current results, but all paths should use one K convention.

## 6. Feature and RGB Cost-Volume Branches Have Different Spatial Centers

- The two stride-2 conv layers place feature cell `j` at input coordinate
  approximately `4j`.
- `F.avg_pool2d(image, 4, 4)` averages `[4j, 4j+3]`, center `4j + 1.5`.
- `_rescale_k` uses the `4j + 1.5` convention.

The feature cost and RGB cost are then stacked into the same cost volume and
processed by the same 3D convolution. Pure horizontal translation largely
cancels the shared offset, but under calibrated rotation/different focal
lengths this mixes the two branches with a potential `1.5 px` spatial offset.
This is a moderate architecture consistency issue, not a demonstrated cause of
the current boundary failure.

## 7. Final `ace02` Gradient Balance

Re-running the zero-update gradient audit on `ace02` gives:

| Term | Gradient share |
| --- | ---: |
| Anchor CE | 29.4% |
| Photometric | 25.5% |
| Contrastive | 13.1% |
| Cycle | 11.0% |
| Census | 11.0% |
| Anchor log-depth | 7.6% |
| Smoothness | 2.5% |

This is substantially better balanced than before: anchor CE dropped from
`58.5%` to `29.4%`. It is still the largest single gradient contributor and
remains nearly orthogonal to photo/census (`cos 0.084`), while anchor
log-depth remains aligned with dense terms.

Contrastive and cycle still have larger gradient shares than their loss-value
shares, but they are now secondary effects. The tested alternatives
(anchor CE off, boundary-anchor decoupling, visibility off) all caused held-out
regressions, so no further loss-weight change is currently justified.

## 8. Minor Issues

- `best_score` resets on continuation and does not consider the initial
  checkpoint; a degrading continuation can still save a worse `best.pt`.
- Internal temporal splits have no temporal guard gap, although frame overlap
  is zero.
- Batch-level weighted means give frames with more valid pixels/anchors
  proportionally more influence.
- Raw-depth smoothness is not normalized by inverse depth or log depth, but
  it is only 2.5% of final gradient norm and strengthening it previously hurt.

## What Is Verified Clean

1. No train/val/test target or source-frame overlap in either the cross-scene
   or internal split manifests.
2. GT depth is not read in the `include_gt=False` training path.
3. SIFT anchors are derived from raw left/right images and calibrated
   geometry, not GT depth.
4. The calibrated transform direction and bidirectional warp/depth
   definitions are internally consistent.
5. Boundary-anchor weighting and cycle visibility modulation were explicitly
   ablated and shown to be useful under the current framework.

## Recommended Fix Order Before Paper Finalization

1. Report unscaled dense depth metrics in addition to per-frame-scaled
   metrics.
2. Remove SIFT-success filtering from dense evaluation and evaluate all
   requested frames.
3. Replace or supplement `dense_score_clean` checkpoint selection with a
   transparent multi-metric rule.
4. Clarify or revise the two-scene-train four-fold protocol; either add a
   standard three-train/one-held-out-scene protocol or explicitly frame the
   current protocol as a stricter generalization stress test.
5. Unify camera K scaling to `scaled_camera_matrix` throughout.
6. Check feature/RGB cost-volume spatial alignment if another architecture
   revision is attempted.

Status update: the evaluation-side fixes, unified K scaling, multi-metric
selection score, and standard LOSO manifests have been implemented and smoke
validated. Re-evaluation also exposed a scene-dependent stereo/GT depth scale
discrepancy in `rock_garden1`; see
`results/FRAMEWORK_FIXES_20261221/REPORT.md`.
