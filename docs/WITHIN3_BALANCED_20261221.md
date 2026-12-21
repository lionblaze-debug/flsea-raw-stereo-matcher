# Scene-Balanced Within-Scene Control — 2026-12-21

## Purpose

Eliminate the scene-size sampling confound identified in the
proportional `within3_temporal` run and repeat the paired
`baseline` vs `ace02` comparison under the same three-scene temporal
split.

Changes from the proportional run:

- Training target budget `256` is allocated equally across the three
  scenes instead of proportionally to scene length.
- Validation selection budget `32` is allocated equally across scenes.
- All other settings, splits, seeds, and test frames are unchanged.
- `rock_garden1` remains excluded from train, validation, and test.

## Balanced Sampling Verification

Selected target/validation budgets recorded in the training logs:

| Split | `canyon1` | `canyon2` | `rock_garden2` |
| --- | ---: | ---: | ---: |
| Selected train targets (256) | 86 | 85 | 85 |
| Prepared train frames (243) | 73 | 85 | 85 |
| Selected validation frames (32) | 11 | 11 | 10 |
| Prepared validation frames (32) | 11 | 11 | 10 |

Thirteen `canyon1` frames were dropped during SIFT preparation, leaving
`73/85/85` actual training frames. `rock_garden2` now contributes 85
prepared training frames, versus 12 selected and far fewer prepared
frames in the proportional run.

## Training and Validation

Balanced stage1 best checkpoints by `selection_score_clean`:

| Seed | Best step | Best score |
| --- | ---: | ---: |
| 20261219 | 300 | 0.46834 |
| 20261220 | 400 | 0.46622 |
| 20261221 | 300 | 0.48399 |

Balanced continuation validation:

| Seed | Baseline best | `ace02` best | Delta |
| --- | ---: | ---: | ---: |
| 20261219 | 0.45946 | 0.45689 | -0.00257 |
| 20261220 | 0.45510 | 0.44670 | -0.00840 |
| 20261221 | 0.47519 | 0.46155 | -0.01364 |

`ace02` wins validation in 3/3 seeds under balanced selection.

## Held-Out Test Results (Macro Over 3 Scenes × 3 Seeds)

| Metric | Baseline | `ace02` | Delta | Scene-seed wins |
| --- | ---: | ---: | ---: | ---: |
| `selection_score_clean` | 0.42658 | 0.42589 | -0.00069 | 4/9 |
| `dense_score_clean` | 0.29439 | 0.29840 | +0.00401 | 4/9 |
| `scaled_abs_rel` | 0.63888 | 0.62867 | -0.01020 | 7/9 |
| `unscaled_abs_rel` | 0.73341 | 0.73278 | -0.00063 | 4/9 |
| `visible_smooth_abs_rel` | 0.15972 | 0.16891 | +0.00919 | 1/9 |
| `visible_boundary_abs_rel` | 0.18425 | 0.18805 | +0.00380 | 4/9 |
| `occluded_boundary_abs_rel` | 0.28293 | 0.27654 | -0.00640 | 6/9 |
| `projectable_boundary_abs_rel` | 0.19604 | 0.19846 | +0.00242 | 4/9 |
| `visible_boundary_gradient_auroc` | 0.55947 | 0.55860 | -0.00086 | 3/9 |
| `texture_leak` | 1.28467 | 1.30932 | +0.02465 | 0/9 |
| `endpoint_error_median_px` | 2.14443 | 1.95850 | -0.18592 | 9/9 |
| `boundary_endpoint_error_median_px` | 2.19571 | 2.01841 | -0.17730 | 9/9 |

Range and edge diagnostics:

| Metric | Baseline | `ace02` | Delta |
| --- | ---: | ---: | ---: |
| `prediction_to_gt_scale` | 1.08545 | 1.09433 | +0.00888 |
| `scaled_std_ratio` | 3.10677 | 3.06037 | -0.04640 |
| `scaled_iqr_ratio` | 1.88559 | 1.84846 | -0.03713 |
| `scaled_p90_p10_ratio` | 2.55548 | 2.48668 | -0.06880 |
| `edge_recall` | 1.02840 | 0.96372 | -0.06469 |

Per-scene deltas (`ace02 - baseline`):

- `canyon1`: `dense_score_clean` -0.00650 (3/3),
  `visible_boundary_abs_rel` -0.00640 (3/3),
  `occluded_boundary_abs_rel` -0.01467 (2/3),
  endpoint median -0.14986 px (3/3).
- `canyon2`: `dense_score_clean` +0.00008 (1/3),
  `visible_boundary_abs_rel` -0.00056 (1/3),
  `occluded_boundary_abs_rel` -0.00521 (3/3),
  endpoint median -0.21221 px (3/3).
- `rock_garden2`: `dense_score_clean` +0.01846 (0/3),
  `visible_smooth_abs_rel` +0.01815 (0/3),
  `visible_boundary_abs_rel` +0.01835 (0/3),
  `occluded_boundary_abs_rel` +0.00070 (1/3),
  endpoint median -0.19569 px (3/3).

Per-seed macro dense score (`ace02 - baseline`):

```text
20261219: +0.00351
20261220: +0.00632
20261221: +0.00221
```

All three balanced seeds move the macro dense score in the same
negative direction for `ace02`.

## Direct Comparison With Proportional Within-Scene Run

Both protocols use the same `within3_temporal` test frames, so absolute
values are directly comparable:

| Metric | Prop baseline | Prop `ace02` | Bal baseline | Bal `ace02` |
| --- | ---: | ---: | ---: | ---: |
| `dense_score_clean` | 0.29850 | 0.29837 | 0.29439 | 0.29840 |
| `scaled_abs_rel` | 0.63060 | 0.62291 | 0.63888 | 0.62867 |
| `visible_smooth_abs_rel` | 0.16478 | 0.16998 | 0.15972 | 0.16891 |
| `visible_boundary_abs_rel` | 0.18718 | 0.18760 | 0.18425 | 0.18805 |
| `occluded_boundary_abs_rel` | 0.28775 | 0.27966 | 0.28293 | 0.27654 |
| `visible_boundary_gradient_auroc` | 0.55472 | 0.55692 | 0.55947 | 0.55860 |
| `texture_leak` | 1.27051 | 1.30445 | 1.28467 | 1.30932 |
| `endpoint_error_median_px` | 2.17449 | 2.00667 | 2.14443 | 1.95850 |

Key reading:

1. Balancing improves the `baseline` dense boundary metrics
   (`dense_score_clean` `0.29850 -> 0.29439`,
   `visible_smooth_abs_rel` `0.16478 -> 0.15972`,
   `visible_boundary_abs_rel` `0.18718 -> 0.18425`).
2. `ace02` dense boundary metrics are almost unchanged by balancing
   (`dense_score_clean` `0.29837 -> 0.29840`).
3. Therefore, under a balanced within-scene protocol, `baseline` is
   better on dense boundary/smooth metrics, while `ace02` is better on
   scaled AbsRel, occluded-boundary AbsRel, and endpoints.
4. The apparent dense-boundary advantage of `ace02` in the proportional
   within-scene run was largely caused by the baseline being weakened
   by scene-size imbalance.

## Findings

1. **Balancing does not rescue `rock_garden2` dense boundary metrics;
   it makes the regression larger and consistent across all three
   seeds.** `rock_garden2` receives 85/243 prepared training frames and
   10/32 validation frames, yet its dense score worsens by +0.01846
   and both smooth/visible boundary AbsRel worsen by about +0.018 in
   3/3 paired seeds.
2. **The boundary smoothing/compression problem is not a sampling
   imbalance artifact.** Both proportional and balanced within-scene
   runs reject the idea that scene size was the main cause.
3. **`ace02` is an endpoint/anchor-geometry recipe, not a dense
   boundary-sharpness recipe.** It improves endpoint median by
   0.186 px and endpoint hit@5 by +0.018 in 9/9 pairs; scaled AbsRel
   improves in 7/9 pairs. Dense boundary score, smooth AbsRel,
   boundary AUROC, and texture leak do not improve under balanced
   within-scene training.
4. **`ace02` remains unchanged on dense boundaries while baseline
   benefits from scene balancing.** This explains the protocol
   dependence without invoking a broken training run.
5. **The global range is still over-dispersed and not solved.**
   `scaled_std_ratio` remains near 3.0, `scaled_iqr_ratio` near 1.85,
   and `scaled_p90_p10_ratio` near 2.5 after `ace02`; global spread
   and local edge contrast remain distinct problems.

## Decision

- Use the **scene-balanced within-scene temporal protocol** as the
  development/efficacy protocol if within-scene evaluation is retained,
  because it removes the strongest scene-size confound and is directly
  paired.
- Keep `loso3_folds` as the cross-scene generalization stress test.
- Do not claim that `ace02` solves boundary compression/smoothing. Its
  robust gains are endpoint geometry, global scale-invariant error, and
  some occluded-boundary improvement; its dense visible-boundary
  behavior is worse than the baseline under balanced within-scene
  training.
- For a paper focused on dense boundary quality, report the tradeoff
  explicitly, or use the balanced baseline as the stronger dense
  boundary reference and treat `ace02` as an anchor/occlusion-oriented
  variant.

## Artifacts

- Protocol summary: `../WITHIN3_ACE02_20261221/protocol_summary.json`
- Full run archive: `within3_balanced_20261221.tar.gz`
- Extracted runs:
  `runs/RAW_WITHIN3/within3_balanced_20261221`
- Automatic summary: `summary/summary.json`, `summary/summary.md`
- Balanced training scripts:
  `scripts/train_raw_within3_balanced_stage1_cpu_hpc.sbatch`,
  `scripts/train_raw_within3_balanced_continue_cpu_hpc.sbatch`
- Shared evaluation script:
  `scripts/eval_raw_within3_test_cpu_hpc.sbatch`
- Training support:
  `--balanced-train-sampling` and `--balanced-val-sampling` in
  `scripts/train_raw_separate_stereo_matcher.py`
