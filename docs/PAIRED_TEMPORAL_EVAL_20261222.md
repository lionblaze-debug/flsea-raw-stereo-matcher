# Paired Temporal-Track Statistics - 2026-12-22

## Purpose

Quantify the `baseline_long_temporal - baseline_long` paired effect
over all 9 scene-seed pairs and verify that the gain is not driven by
one scene or one seed.

## Protocol

- 3 seeds x 3 scenes = 9 paired evaluations.
- Same stage1 checkpoint, protocol, and 1000-step continuation.
- Bootstrap: 10,000 resamples over the 9 scene-seed pairs.
- Deltas are `baseline_long_temporal - baseline_long`.

## Key Results

| Metric | Mean delta | Bootstrap 95% CI | Wins |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | -0.002490 | [-0.003160, -0.001827] | 9/9 |
| `scaled_abs_rel` | -0.008571 | [-0.009826, -0.007354] | 9/9 |
| `visible_smooth_abs_rel` | -0.003198 | [-0.003808, -0.002644] | 9/9 |
| `visible_boundary_abs_rel` | -0.002247 | [-0.002915, -0.001573] | 9/9 |
| `occluded_boundary_abs_rel` | -0.002649 | [-0.003206, -0.002142] | 9/9 |
| `projectable_boundary_abs_rel` | -0.002405 | [-0.002996, -0.001815] | 9/9 |
| `visible_boundary_gradient_auroc` | +0.000973 | [+0.000730, +0.001230] | 9/9 |
| `texture_leak` | -0.002701 | [-0.004452, -0.000616] | 7/9 |
| `endpoint_error_median_px` | -0.002333 | [-0.004006, -0.000795] | 7/9 |
| `endpoint_hit_at_5px` | +0.002545 | [+0.001783, +0.003392] | 9/9 |
| `boundary_endpoint_hit_at_5px` | +0.002842 | [+0.001746, +0.003956] | 9/9 |

`boundary_endpoint_error_median_px` improved by `0.00393 px` in 6/9
pairs, but its bootstrap CI `[-0.00931, +0.00097]` includes zero.

## Per-Scene Dense Delta

```text
canyon1:       -0.00281
canyon2:       -0.00303
rock_garden2:  -0.00164
```

## Per-Seed Dense Delta

```text
20261219:  -0.00251
20261220:  -0.00329
20261221:  -0.00168
```

## Interpretation

1. The temporal-track gain is consistent across all 9 scene-seed pairs
   for the primary dense, boundary, and global-AbsRel metrics.
2. Every scene and every seed improves on `dense_score_clean`.
3. The strongest uncertainty is the boundary endpoint median, which is
   improved on average but not reliably separable from zero.
4. These statistics support the positive average effect, but do not
   replace the wrong-frame and spatial-shuffle mechanism controls.

## Artifacts

- `paired_summary.json`
- Summarizer:
  `scripts/summarize_paired_eval.py`

