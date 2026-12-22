# Raw Stereo LOSO3 Fold0 Pilot - 2026-12-22

Historical pilot report. The completed three-fold result is recorded
in `RAW_LOSO3_THREEFOLD_20261222.md`.

## Protocol

- Clean `loso3_folds/fold0`.
- Train scenes: `canyon1`, `canyon2`.
- Held-out validation and test scene: `rock_garden2`.
- Seed: `20261219`.
- Stage1: from scratch, 400 steps.
- Continuation: 1000 steps.
- Inference: pair-only raw stereo.
- Paired arms:
  - `baseline_long`;
  - `temporal_w050` with training-only track-depth supervision.

Jobs:

```text
5287561  stage1
5287903  baseline_long continuation
5287904  temporal_w050 continuation
5289507  baseline_long test evaluation
5289508  temporal_w050 test evaluation
```

## Held-Out Results

| Metric | `baseline_long` | `temporal_w050` | Delta |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.37448 | **0.36648** | -0.00800 |
| `dense_score_clean` | 0.25758 | **0.25240** | -0.00518 |
| `scaled_abs_rel` | 0.58274 | **0.56595** | -0.01678 |
| `visible_smooth_abs_rel` | 0.12433 | **0.11986** | -0.00447 |
| `visible_boundary_abs_rel` | 0.15209 | **0.14724** | -0.00486 |
| `occluded_boundary_abs_rel` | 0.21681 | **0.21220** | -0.00460 |
| `projectable_boundary_abs_rel` | 0.16353 | **0.15860** | -0.00493 |
| `visible_boundary_gradient_auroc` | 0.57807 | **0.57935** | +0.00128 |
| `texture_leak` | 1.38164 | **1.37732** | -0.00432 |
| `scaled_std_ratio` | 2.09753 | 2.05773 | -0.03979 |
| `endpoint_error_median_px` | **2.01652** | 2.02215 | +0.00562 |
| `endpoint_hit_at_5px` | 0.93105 | **0.93756** | +0.00651 |
| `boundary_endpoint_error_median_px` | 2.04462 | **2.04425** | -0.00036 |
| `boundary_endpoint_hit_at_5px` | 0.90617 | **0.91277** | +0.00660 |

## Interpretation

1. The track-depth supervision gain transfers to a completely
   scene-isolated test scene.
2. All primary dense, smooth, visible-boundary, occluded-boundary, and
   projectable-boundary metrics improve.
3. Endpoint hit@5 improves by `+0.65 pp`; endpoint median changes by
   only `+0.0056 px`, which is negligible relative to the dense gain.
4. Texture leak and dynamic-range ratios also move in the favorable
   direction.

## Decision

- Keep `temporal_w050` as the promoted candidate.
- This is a strong single-fold pilot, not yet a full cross-scene claim.
- Run clean LOSO3 folds 1 and 2 with the same paired protocol before
  finalizing the paper table.

## Artifacts

- `baseline_long.json`
- `temporal_w050.json`
- LOSO3 entry scripts:
  `scripts/train_raw_loso3_*_gpu_hpc.sbatch`
  and `scripts/eval_raw_loso3_test_gpu_hpc.sbatch`.

