# Raw Stereo Longer-Budget Control - 2026-12-22

## Purpose

Test whether the observed dense-depth gap of the raw-stereo matcher is
partly caused by its short 400 + 200 step training schedule.

The stage1 checkpoint stays unchanged. The `baseline_long` continuation
uses the exact `baseline` loss recipe but runs 1000 continuation steps
instead of 200, with validation every 100 steps. No temporal model or
new loss is introduced in this control.

## Protocol

- Seeds: `20261219`, `20261220`, `20261221`.
- Scenes: `canyon1`, `canyon2`, `rock_garden2`.
- Test: `within3_temporal/test_eval_valid.jsonl`.
- Stage1: existing balanced stage1 checkpoint per seed.
- Continuation: 1000 steps, learning rate `1e-4`, GPU.
- Selection: validation `selection_score_clean`.
- Arithmetic:

```text
baseline      = 400 stage1 + 200 continuation steps
baseline_long = 400 stage1 + 1000 continuation steps
```

GPU jobs:

```text
5277275  seed20261219
5278368  seed20261220
5278369  seed20261221
```

GPU evaluation jobs:

```text
5278222  seed20261219
5279281  seed20261220
5279282  seed20261221
```

Best validation steps:

```text
seed20261219: step 900
seed20261220: step 1000
seed20261221: step 700
```

These results indicate that the short continuation budget was not a
converged regime.

## Three-Seed Test Macro

| Metric | baseline | baseline_long | Delta | Wins |
| --- | ---: | ---: | ---: | ---: |
| `selection_score_clean` | 0.42514 | **0.41677** | -0.00836 | 9/9 |
| `dense_score_clean` | 0.29358 | **0.28926** | -0.00433 | 7/9 |
| `scaled_abs_rel` | 0.63577 | **0.62211** | -0.01366 | 9/9 |
| `unscaled_abs_rel` | 0.73703 | **0.72426** | -0.01277 | 8/9 |
| `visible_smooth_abs_rel` | 0.15807 | **0.15415** | -0.00392 | 6/9 |
| `visible_boundary_abs_rel` | 0.18335 | **0.17913** | -0.00422 | 7/9 |
| `occluded_boundary_abs_rel` | 0.28241 | **0.27119** | -0.01122 | 9/9 |
| `projectable_boundary_abs_rel` | 0.19511 | **0.18984** | -0.00528 | 8/9 |
| `visible_boundary_gradient_auroc` | 0.55906 | **0.55949** | +0.00043 | 4/9 |
| `texture_leak` | 1.27663 | **1.27054** | -0.00609 | 6/9 |
| `scaled_std_ratio` | 3.07789 | 3.04397 | -0.03392 | - |
| `scaled_iqr_ratio` | 1.88529 | 1.83510 | -0.05019 | - |
| `scaled_p90_p10_ratio` | 2.52642 | 2.44980 | -0.07662 | - |
| `edge_recall` | 1.02043 | 0.98924 | -0.03120 | - |
| `endpoint_error_median_px` | 2.14984 | **2.14050** | -0.00934 | 6/9 |
| `endpoint_hit_at_5px` | 0.94108 | **0.95231** | +0.01123 | 9/9 |
| `boundary_endpoint_error_median_px` | 2.20714 | **2.18544** | -0.02170 | 7/9 |
| `boundary_endpoint_hit_at_5px` | 0.90997 | **0.92786** | +0.01789 | 9/9 |

## Comparison With `ace02`

`baseline_long` is now the strongest dense arm:

```text
dense_score_clean: baseline_long 0.28926 vs ace02 0.29741
visible boundary:  baseline_long 0.17913 vs ace02 0.18703
occluded boundary: baseline_long 0.27119 vs ace02 0.27610
texture leak:      baseline_long 1.27054 vs ace02 1.30338
```

`ace02` remains the endpoint specialist:

```text
endpoint median:   ace02 1.96412 vs baseline_long 2.14050
endpoint hit@5:    ace02 0.95882 vs baseline_long 0.95231
```

The long-budget dense arm passes all dense/smooth/boundary/texture checks
against the original baseline. It does not pass the endpoint-specialist
check against `ace02`, which is expected because it uses the baseline
loss recipe.

## Interpretation

1. The original 600-step raw-stereo model was materially under-trained.
   Extending the same loss to 1000 continuation steps improves dense
   accuracy, boundary accuracy, occlusion, texture leak, and endpoint
   hit rates simultaneously across three seeds and three scenes.
2. Part of the previously observed "stereo is worse than P8 on dense
   depth" gap was therefore a training-budget confound, not an
   irreducible failure of stereo geometry.
3. The long-budget arm still does not reach P8 dense boundary accuracy.
   Longer training narrows the gap but does not solve boundary
   compression.
4. The convergence audit was correct that the original short schedule
   was not a converged comparison.

## Decision

- Promote `baseline_long` to the new dense raw-stereo reference.
- Do not compare future stereo methods only against the 200-step
  continuation model.
- Keep `ace02` as the endpoint/occlusion-specialist arm.
- Proceed to the next controlled step: add training-only temporal
  supervision to `baseline_long` without changing the pair-only
  inference interface.

## Artifacts

- `summary.json`
- Evaluation root:
  `runs/RAW_WITHIN3/within3_balanced_20261221/eval_test_valid/baseline_long`
- Training entry:
  `scripts/train_raw_within3_long_gpu_hpc.sbatch`

