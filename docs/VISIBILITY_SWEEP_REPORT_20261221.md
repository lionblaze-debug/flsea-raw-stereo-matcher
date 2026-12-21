# Clean Three-Scene Cycle Visibility Weighting Sweep

Date: 2026-12-21

## Purpose

Use the revalidated bidirectional stereo cycle visibility signal on the
clean three-scene balanced within-scene protocol, and test whether
stronger visibility weighting can improve occluded-boundary accuracy
without degrading dense boundary structure.

All arms use the same balanced stage1 checkpoint per seed and the same
`ace02` recipe; only the visibility floor and occlusion temperature
change.

## Configurations

| Arm | `dense_visibility_floor` | `occlusion_temperature` | Other weights |
| --- | ---: | ---: | --- |
| `ace02` (control) | 0.20 | 0.25 | fixed |
| `vis_mild` | 0.10 | 0.20 | same as `ace02` |
| `vis_sharp` | 0.05 | 0.10 | same as `ace02` |

Protocol:

- Seeds: `20261219`, `20261220`, `20261221`
- Balanced training selection: `86 / 85 / 85` before SIFT filtering
- Validation selection: `11 / 11 / 10`
- Continuation: 200 steps, `lr=1e-4`, `batch_size=2`
- Test manifest: `within3_temporal/test_eval_valid.jsonl`
- Test sampling: 64 valid frames per non-small scene, all 43
  `rock_garden2` frames

## Validation

Best `selection_score_clean`:

| Seed | baseline | `ace02` | `vis_mild` | `vis_sharp` |
| --- | ---: | ---: | ---: | ---: |
| 20261219 | 0.45946 | 0.45689 | **0.45468** | 0.45801 |
| 20261220 | 0.45510 | **0.44670** | 0.44768 | 0.45242 |
| 20261221 | 0.47519 | **0.46155** | 0.47074 | 0.47755 |

`vis_mild` wins one seed, `vis_sharp` wins no seed; stronger visibility
weighting does not improve balanced validation as a trend.

## Held-Out Test Results

Mean over three scenes and three seeds:

| Metric | baseline | `ace02` | `vis_mild` | `vis_sharp` |
| --- | ---: | ---: | ---: | ---: |
| `selection_score_clean` | 0.42514 | 0.42432 | 0.42636 | 0.42925 |
| `dense_score_clean` | **0.29358** | 0.29741 | 0.29843 | 0.29945 |
| `scaled_abs_rel` | 0.63577 | **0.62560** | 0.62871 | 0.63501 |
| `unscaled_abs_rel` | 0.73703 | **0.73644** | 0.74128 | 0.74747 |
| `visible_smooth_abs_rel` | **0.15807** | 0.16704 | 0.16980 | 0.17092 |
| `visible_boundary_abs_rel` | **0.18335** | 0.18703 | 0.18795 | 0.18885 |
| `occluded_boundary_abs_rel` | 0.28241 | **0.27610** | 0.27702 | 0.27982 |
| `visible_boundary_gradient_auroc` | **0.55906** | 0.55848 | 0.55805 | 0.55762 |
| `texture_leak` | **1.27663** | 1.30338 | 1.29828 | 1.29675 |
| `edge_recall` | 1.02043 | 0.95175 | 0.96173 | 0.96954 |
| `endpoint_error_median_px` | 2.14984 | 1.96412 | 1.94761 | **1.92008** |
| `boundary_endpoint_error_median_px` | 2.20714 | 2.03386 | 2.02102 | **1.99854** |

## Paired Deltas vs `ace02`

`vis_mild`:

```text
dense_score_clean            +0.00103
visible_smooth_abs_rel       +0.00276
visible_boundary_abs_rel     +0.00092
occluded_boundary_abs_rel    +0.00092
texture_leak                 -0.00510
scaled_abs_rel               +0.00312
endpoint_error_median_px     -0.01651
```

`vis_sharp`:

```text
dense_score_clean            +0.00204
visible_smooth_abs_rel       +0.00388
visible_boundary_abs_rel     +0.00183
occluded_boundary_abs_rel    +0.00372
texture_leak                 -0.00663
scaled_abs_rel               +0.00941
endpoint_error_median_px     -0.04404
```

## Decision Gate

Neither arm passes the pre-registered gate:

- occluded-boundary AbsRel is slightly worse than `ace02` for both arms;
- dense score, visible boundary, smooth AbsRel, and boundary AUROC all
  degrade monotonically with stronger visibility weighting;
- endpoint error improves slightly, but this is a secondary endpoint
  effect and cannot justify the simultaneous dense-boundary regression;
- texture leak is slightly lower than `ace02` but still worse than
  baseline.

Stop the cycle-visibility weighting branch. Do not train a visibility
head or lower the floor further.

The clean-scene audit still validates cycle error as a real occlusion
observation (`occlusion_all` AUROC about `0.67`). The negative result is
about the current loss interface: stronger soft masking does not
translate the observation into improved occluded-boundary depth.

## Artifacts

- `visibility_summary_valid/summary.json`
- `visibility_summary_valid/summary.md`
- `vis_results.tar.gz`
- Shared continuation script:
  `scripts/train_raw_within3_balanced_continue_cpu_hpc.sbatch`
- Evaluation script:
  `scripts/eval_raw_within3_test_cpu_hpc.sbatch`
- Summarizer:
  `scripts/summarize_within3_pareto.py`
