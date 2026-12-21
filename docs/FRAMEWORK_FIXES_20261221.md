# High-Priority Framework Fixes

Date: 2026-12-21

## Implemented Fixes

### 1. Dense evaluation no longer drops frames due to SIFT failure

`prepare_raw_frames` now keeps every evaluation frame when `include_gt=True`.
Frames with fewer than `min_points` SIFT anchors receive an empty endpoint
subset but still participate in dense GT evaluation.

After re-evaluating the existing checkpoints, dense frame counts are now:

```text
fold0  32 / 32
fold1  32 / 32
fold2  32 / 32
fold3  32 / 32
```

Previously fold1 and fold3 lost 1 and 4 frames respectively.

### 2. Unscaled metrics are now reported

`evaluate_clean_matcher` now reports both existing scaled metrics and:

- `unscaled_abs_rel`
- `unscaled_visible_smooth_abs_rel`
- `unscaled_visible_boundary_abs_rel`
- `unscaled_occluded_boundary_abs_rel`
- `unscaled_projectable_boundary_abs_rel`
- `prediction_to_gt_scale = median(prediction / gt)`

Scaled metrics are retained for continuity and relative-shape comparison.

### 3. Checkpoint selection now uses a transparent multi-metric score

Added:

```text
selection_score_clean =
    0.25 * scaled_abs_rel
  + 0.25 * visible_smooth_abs_rel
  + 0.25 * visible_boundary_abs_rel
  + 0.25 * occluded_boundary_abs_rel
  + 0.25 * (1 - visible_boundary_gradient_auroc)
```

Checkpoint selection uses this score first and falls back to
`dense_score_clean` only for backward compatibility.

The selection terms are deliberately scale-invariant because the audit found
a scene-specific stereo/GT calibration mismatch in `rock_garden1`.
Unscaled metrics are still computed and reported for data-quality auditing,
but are not used to rank checkpoints across scenes.

### 4. Camera matrix scaling is unified

The main training/evaluation path now uses `scaled_camera_matrix` for model
geometry, anchor triangulation, endpoint projection, and GT visibility.
The gradient audit script was updated to use the same convention.

### 5. Standard LOSO protocol manifests created

`scripts/build_loso_protocol.py` generated `manifests_protocols/loso_folds`:

| Fold | Held-out scene | Training scenes | Val frames | Test frames |
| --- | --- | --- | ---: | ---: |
| 0 | rock_garden2 | canyon1, canyon2, rock_garden1 | 149 | 150 |
| 1 | canyon2 | canyon1, rock_garden1, rock_garden2 | 1178 | 1178 |
| 2 | canyon1 | canyon2, rock_garden1, rock_garden2 | 1898 | 1899 |
| 3 | rock_garden1 | canyon1, canyon2, rock_garden2 | 430 | 431 |

The held-out scene is split temporally into validation and test halves with a
6-entry guard gap. All train/val/test target and source-frame overlaps are
zero.

## Fixed Re-Evaluation of Existing Checkpoints

The old-protocol baseline and `ace02` checkpoints were re-evaluated with the
fixed evaluator (all 32 frames/fold, unified K, unscaled metrics).

### Scaled metrics

| Metric | Baseline | `ace02` | Delta |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | 0.30388 | **0.29089** | -0.01300 |
| Scaled AbsRel | 0.60339 | **0.58934** | -0.01406 |
| Visible smooth AbsRel | 0.16834 | **0.15864** | -0.00970 |
| Visible boundary AbsRel | 0.19645 | **0.18366** | -0.01279 |
| Occluded boundary AbsRel | 0.33513 | **0.30905** | -0.02608 |
| Endpoint median (px) | 2.13591 | **1.93925** | -0.19665 |
| Endpoint hit@5 | 0.92588 | **0.94495** | +0.01907 |

The scaled and endpoint conclusions remain: `ace02` improves over baseline.

### Unscaled metrics

| Metric | Baseline | `ace02` | Delta | Wins |
| --- | ---: | ---: | ---: | ---: |
| Unscaled AbsRel | **0.91313** | 0.92561 | +0.01248 | 1/4 |
| Unscaled smooth AbsRel | **0.37840** | 0.38755 | +0.00915 | 2/4 |
| Unscaled visible boundary | **0.37922** | 0.39036 | +0.01114 | 2/4 |
| Unscaled occluded boundary | 0.47559 | **0.47232** | -0.00327 | 3/4 |
| Prediction / GT scale | **1.28999** | 1.30757 | +0.01758 | 0/4 |

This is the key new finding: **`ace02` improves relative geometry and endpoint
reprojection, but not unscaled dense metric depth**. Per-frame scale alignment
had hidden a persistent metric-scale bias.

### Scene-dependent GT/stereo scale discrepancy

Across eight sampled frames per scene, median triangulated-SIFT depth divided
by GT depth is:

```text
canyon1       0.975
canyon2       1.064
rock_garden1  1.956
rock_garden2  1.157
```

Projecting GT depth through the calibrated stereo transform and comparing it
with actual SIFT matches gives:

| Scene | Median SIFT dx / GT-projected dx | Median vertical residual |
| --- | ---: | ---: |
| canyon1 | 1.014 | 1.65 px |
| canyon2 | 0.995 | 1.49 px |
| rock_garden1 | **0.473** | **8.3 px** |
| rock_garden2 | 0.857 | 1.02 px |

`rock_garden1` is not merely a uniform GT scale offset: its actual SIFT
disparity is about half the GT-projected disparity and its vertical agreement
is much worse. This points to a scene-specific calibration/intrinsic/GT
generation mismatch, not a model error.

`rock_garden1` has an approximately 2x discrepancy between calibrated stereo
triangulation and GT depth. This explains the fold1
`prediction_to_gt_scale ~= 2.06-2.10` and means that per-frame scaling is
masking a dataset/calibration alignment problem. Under the strict
GT-free-training constraint this cannot be corrected using GT labels in
training; it must be treated as a dataset/calibration caveat or resolved from
dataset metadata before claiming metric dense depth.

## Remaining Work

1. Retrain baseline and `ace02` under `loso_folds` with the new selection
   score and corrected K convention.
2. Report scaled and unscaled metrics side by side.
3. Investigate `rock_garden1` stereo/GT depth scale from dataset metadata or
   calibration provenance; do not silently use GT to rescale training.
4. Feature/RGB spatial-center alignment remains a lower-priority architectural
   question and was not changed.

## Artifacts

- `loso_protocol_summary.json`
- `fixed_eval_base/fold{0..3}.json`
- `fixed_eval_ace02/fold{0..3}.json`
- Scripts:
  - `scripts/build_loso_protocol.py`
  - `scripts/eval_framework_fixed_cpu_hpc.sbatch`
- Remote jobs:
  - `5248816`, `5248817`, both `COMPLETED`.
