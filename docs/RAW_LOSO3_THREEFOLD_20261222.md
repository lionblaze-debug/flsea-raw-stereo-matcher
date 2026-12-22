# Raw Stereo LOSO3 Three-Fold Result - 2026-12-22

Single-seed screen superseded by the final two-seed result in
`RAW_LOSO3_TWOSEED_20261223.md`.

## Protocol

- Clean three-scene LOSO3 protocol; `rock_garden1` is excluded.
- `fold0`: train `canyon1 + canyon2`, held-out test `rock_garden2`.
- `fold1`: train `canyon1 + rock_garden2`, held-out test `canyon2`.
- `fold2`: train `canyon2 + rock_garden2`, held-out test `canyon1`.
- Seed: `20261219`.
- Paired arms: `baseline_long` and `temporal_w050`.
- Training budget: 400 shared stage1 steps plus 1000 continuation steps.
- Inference: pair-only raw stereo; no PoseNet and no temporal input.

## Three-Fold Macro Results

| Metric | `baseline_long` | `temporal_w050` | Mean delta | Folds improved |
| --- | ---: | ---: | ---: | ---: |
| `selection_score_clean` | 0.43212 | **0.42151** | -0.01061 | 3/3 |
| `dense_score_clean` | 0.28737 | **0.28003** | -0.00734 | 3/3 |
| `scaled_abs_rel` | 0.65964 | **0.64156** | -0.01809 | 3/3 |
| `visible_smooth_abs_rel` | 0.15139 | **0.14449** | -0.00690 | 3/3 |
| `visible_boundary_abs_rel` | 0.17985 | **0.17306** | -0.00680 | 3/3 |
| `occluded_boundary_abs_rel` | 0.30755 | **0.29904** | -0.00851 | 3/3 |
| `projectable_boundary_abs_rel` | 0.20836 | **0.20123** | -0.00712 | 3/3 |
| `visible_boundary_gradient_auroc` | 0.56995 | **0.57212** | +0.00217 | 3/3 |
| `texture_leak` | 1.36226 | **1.35734** | -0.00492 | 3/3 |
| `scaled_std_ratio` | 1.80518 | **1.78132** | -0.02386 | 3/3 |
| `endpoint_error_median_px` | **2.08832** | 2.09676 | +0.00844 | 0/3 |
| `endpoint_hit_at_5px` | 0.94098 | **0.94556** | +0.00458 | 3/3 |
| `boundary_endpoint_error_median_px` | **2.11426** | 2.11749 | +0.00323 | 1/3 |
| `boundary_endpoint_hit_at_5px` | 0.91619 | **0.91977** | +0.00358 | 3/3 |

## Per-Fold Dense And Boundary Deltas

| Fold | Held-out scene | Dense delta | Visible boundary delta | Occluded boundary delta | Endpoint hit@5 delta |
| --- | --- | ---: | ---: | ---: | ---: |
| fold0 | `rock_garden2` | -0.00518 | -0.00486 | -0.00460 | +0.00651 |
| fold1 | `canyon2` | -0.00929 | -0.00846 | -0.01276 | +0.00536 |
| fold2 | `canyon1` | -0.00755 | -0.00707 | -0.00816 | +0.00188 |

Negative dense/boundary deltas and positive endpoint-hit deltas are
improvements.

## Interpretation

1. The scene-isolated gate passes on all three held-out scenes for
   dense score, scaled AbsRel, smooth depth, visible boundary,
   occluded boundary, projectable boundary, boundary AUROC, texture
   leak, and endpoint hit@5.
2. The improvement survives removing `rock_garden1` from both
   training and evaluation.
3. The mechanism remains training-only spatially coherent
   track-depth supervision. Inference stays a pair-only raw-stereo
   matcher.
4. The known tradeoff also transfers: endpoint hit@5 improves, while
   endpoint median error regresses by a small `+0.00844 px` on macro
   average.
5. This is a complete three-fold, single-seed cross-scene screen. It
   is stronger than the fold0 pilot but still should be reported as a
   clean LOSO3 screen until additional seeds are run.

## Decision

- Keep `temporal_w050` as the promoted pair-only dense method.
- Use the three-seed within-scene balanced result as the main
  robustness table and this clean LOSO3 result as the scene-isolated
  generalization table.
- If compute is expanded, add one or two seeds on LOSO3 while keeping
  the paired `baseline_long` control.
