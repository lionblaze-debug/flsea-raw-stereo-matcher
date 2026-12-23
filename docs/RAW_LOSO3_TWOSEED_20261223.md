# Raw Stereo Clean LOSO3 Two-Seed Result - 2026-12-23

Historical w050 result. The final method is `tracked_w075`; see
`TRACKED_W075_FINAL_20261223.md`.

## Protocol

- Clean three-scene LOSO3 protocol; `rock_garden1` is excluded.
- `fold0`: train `canyon1 + canyon2`, held-out test `rock_garden2`.
- `fold1`: train `canyon1 + rock_garden2`, held-out test `canyon2`.
- `fold2`: train `canyon2 + rock_garden2`, held-out test `canyon1`.
- Seeds: `20261219`, `20261220`.
- Paired arms: `baseline_long` and `temporal_w050`.
- Training budget: 400 shared stage1 steps plus 1000 continuation steps.
- Inference: pair-only raw stereo; no PoseNet and no temporal input.

## Six-Pair Macro Results

The table macro-averages all six independent held-out fold-seed pairs.

| Metric | `baseline_long` | `temporal_w050` | Mean delta | Pairs improved |
| --- | ---: | ---: | ---: | ---: |
| `selection_score_clean` | 0.43169 | **0.42243** | -0.00926 | 6/6 |
| `dense_score_clean` | 0.28548 | **0.27984** | -0.00564 | 6/6 |
| `scaled_abs_rel` | 0.66049 | **0.64409** | -0.01640 | 6/6 |
| `visible_smooth_abs_rel` | 0.15267 | **0.14601** | -0.00666 | 6/6 |
| `visible_boundary_abs_rel` | 0.17797 | **0.17289** | -0.00509 | 6/6 |
| `occluded_boundary_abs_rel` | 0.30561 | **0.29892** | -0.00669 | 6/6 |
| `projectable_boundary_abs_rel` | 0.20611 | **0.20055** | -0.00556 | 6/6 |
| `visible_boundary_gradient_auroc` | 0.56998 | **0.57218** | +0.00220 | 6/6 |
| `texture_leak` | 1.37171 | **1.36458** | -0.00713 | 6/6 |
| `scaled_std_ratio` | 1.82517 | **1.80364** | -0.02153 | 5/6 |
| `endpoint_error_median_px` | **2.09409** | 2.09836 | +0.00428 | 1/6 |
| `endpoint_hit_at_5px` | 0.94559 | **0.95024** | +0.00465 | 6/6 |
| `boundary_endpoint_error_median_px` | **2.10699** | 2.10759 | +0.00060 | 4/6 |
| `boundary_endpoint_hit_at_5px` | 0.92314 | **0.92916** | +0.00602 | 6/6 |

## Interpretation

1. All six held-out fold-seed pairs improve on dense score, scaled
   AbsRel, smooth depth, visible boundary, occluded boundary,
   projectable boundary, boundary AUROC, texture leak, and endpoint
   hit@5.
2. Both seeds reproduce the same mechanism: training-only spatially
   coherent track-depth supervision improves a pair-only raw-stereo
   inference network.
3. The endpoint-median tradeoff is small (`+0.00428 px` macro average)
   while endpoint hit@5 improves in 6/6 pairs.
4. Together with the three-seed within-scene balanced result, this is
   sufficient as the main paper evidence. A third LOSO3 seed is not
   needed unless a reviewer explicitly requests it.

## Decision

- Finalize `temporal_w050` as the pair-only dense raw-stereo method.
- Use the three-seed within-scene table for main robustness and the
  two-seed, three-fold LOSO3 table for scene-isolated generalization.
- Move compute priority to manuscript integration and figures.
