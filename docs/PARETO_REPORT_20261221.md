# Balanced Within-Scene Pareto Interpolation Arms — 2026-12-21

## Purpose

Following the failed zero-training fusion gate, test whether two
intermediate loss configurations from the existing balanced stage1
checkpoints can recover the `baseline` dense-boundary behavior while
retaining `ace02` endpoint/occluded-boundary gains.

No stage1 retraining was performed. All arms use the same balanced
within-scene protocol, same seeds, same 200 continuation steps, and
same test frames as the `baseline` and `ace02` comparison.

## Configurations

Common for all arms:

- `anchor_log_depth_ratio=0.5`
- `cycle_weight=0.05`
- `smooth_weight=0.005`
- `boundary_anchor_weight=2.0`
- `boundary_neighbor_radius=48`
- `boundary_depth_ratio=1.25`
- balanced train sampling (selected `86/85/85`; prepared `73/85/85`)
- balanced validation sampling (`11/11/10`)

| Arm | anchor | anchor CE ratio | photo | census | contrastive |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1.0 | 1.0 | 0.10 | 0.05 | 0.05 |
| `ce1_photo` | 0.1 | 1.0 | 1.0 | 0.5 | 0.01 |
| `mid` | 0.3 | 0.45 | 0.3 | 0.15 | 0.02 |
| `ace02` | 0.1 | 0.2 | 1.0 | 0.5 | 0.01 |

`ce1_photo` isolates hard-bin anchor-CE reduction from the
photo-dominant recipe. `mid` is the rounded log-space midpoint between
`baseline` and `ace02`.

## Validation

Best `selection_score_clean` on the balanced 32-frame validation
sample:

| Seed | baseline | ce1_photo | mid | ace02 |
| --- | ---: | ---: | ---: | ---: |
| 20261219 | 0.45946 | **0.45483** | 0.45818 | 0.45689 |
| 20261220 | 0.45510 | **0.44545** | 0.45025 | 0.44670 |
| 20261221 | 0.47519 | 0.46882 | 0.47487 | **0.46155** |

`ce1_photo` beats `baseline` in 3/3 seeds and is competitive with
`ace02` on two seeds, but does not reach `ace02` on seed3.

## Held-Out Test Macro (3 Scenes x 3 Seeds)

| Metric | baseline | ace02 | ce1_photo | mid |
| --- | ---: | ---: | ---: | ---: |
| `selection_score_clean` | 0.42658 | 0.42589 | **0.42435** | 0.42524 |
| `dense_score_clean` | **0.29439** | 0.29840 | 0.29450 | 0.29527 |
| `scaled_abs_rel` | 0.63888 | **0.62867** | 0.63186 | 0.63248 |
| `unscaled_abs_rel` | 0.73341 | 0.73278 | 0.73406 | **0.72989** |
| `visible_smooth_abs_rel` | **0.15972** | 0.16891 | 0.16273 | 0.16186 |
| `visible_boundary_abs_rel` | **0.18425** | 0.18805 | 0.18434 | 0.18504 |
| `occluded_boundary_abs_rel` | 0.28293 | **0.27654** | 0.27787 | 0.28068 |
| `projectable_boundary_abs_rel` | 0.19604 | 0.19846 | **0.19546** | 0.19638 |
| `visible_boundary_gradient_auroc` | **0.55947** | 0.55860 | 0.55938 | 0.55911 |
| `texture_leak` | **1.28467** | 1.30932 | 1.29556 | 1.29149 |
| `edge_recall` | 1.02840 | 0.96372 | 0.99057 | 0.99945 |
| `endpoint_error_median_px` | 2.14443 | **1.95850** | 2.10348 | 2.12537 |
| `boundary_endpoint_error_median_px` | 2.19571 | **2.01841** | 2.14375 | 2.17425 |

## Pre-Registered Gate

For an arm to pass, it had to:

- have macro dense score at or better than `baseline`,
- have visible smooth and visible boundary at or better than `baseline`,
- have endpoint and occluded boundary at or better than `ace02`,
- not worsen texture leak relative to `baseline`.

Neither arm passes:

```text
ce1_photo: dense +0.00011 (tie-level), smooth +0.00301,
           visible boundary +0.00009, texture +0.01089,
           occluded -0.00507, scaled AbsRel -0.00702,
           endpoint -0.04094 (all vs baseline);
           endpoint is still +0.14498 worse than ace02.

mid:       dense +0.00088, smooth +0.00214,
           visible boundary +0.00079, texture +0.00682,
           occluded -0.00226, scaled AbsRel -0.00640,
           endpoint -0.01906 (all vs baseline);
           endpoint is still +0.16686 worse than ace02.
```

Per-seed dense trend for `ce1_photo`:

```text
20261219: -0.00102
20261220: -0.00016
20261221: +0.00152
```

`ce1_photo` improves dense score on two seeds and is nearly tied on
the macro, but does not meet smooth-boundary or texture criteria.

Per-scene dense/endpoint summary:

- `canyon1`: `ce1_photo` dense `0.29646` vs baseline `0.30321`;
  endpoint `2.2454` vs baseline `2.2797` and ace02 `2.1299`.
- `canyon2`: `ce1_photo` dense `0.26615` vs baseline `0.26734`;
  endpoint `1.9602` vs baseline `2.0039` and ace02 `1.7917`.
- `rock_garden2`: `ce1_photo` dense `0.32089` vs baseline `0.31260`
  and ace02 `0.33107`; endpoint `2.1048` vs baseline `2.1497` and
  ace02 `1.9540`.

## Findings

1. **The dense-boundary vs endpoint/occlusion tradeoff is monotonic
   along this interpolation path.** `baseline` is strongest on dense
   visible boundary; `ace02` is strongest on endpoints and occluded
   boundary; `ce1_photo` and `mid` occupy intermediate positions.
2. **`ce1_photo` is the least-bad compromise but not a strict
   Pareto win.** It nearly ties baseline on dense score
   (`+0.00011`), improves scaled AbsRel and occluded boundary, and
   improves endpoints in 3/3 seeds, but worsens smooth AbsRel,
   texture leak, and `rock_garden2` dense score.
3. **`mid` does not outperform `ce1_photo` on the dense/endpoint
   tradeoff.** It brings `edge_recall` close to 1.0
   (`0.99945`) but has worse dense score and endpoint error than
   `ce1_photo`.
4. **No new strict Pareto arm was found.** Together with the failed
   zero-training fusion diagnostics, this rejects simple output
   fusion, parameter interpolation, and these two loss-weight
   interpolations as solutions to the dense boundary problem.

## Decision

Stop further weighting/fusion search on the current raw stereo
matcher. Do not launch a new boundary module or a new
cross-scene campaign for a non-existent winner.

For paper consolidation:

- Use balanced within-scene as the main efficacy protocol.
- Keep `baseline` as the dense-boundary reference and `ace02` as the
  endpoint/occluded-boundary variant; report their tradeoff
  explicitly.
- If an operational single checkpoint is required and endpoint
  improvement matters, `ce1_photo` is the conservative compromise,
  but it cannot be claimed to solve dense boundary smoothing or to
  dominate `ace02` on endpoints.
- If the paper's central claim is dense boundary improvement, the
  honest conclusion is that the current independent boundary
  observation is insufficient; further method work needs a new
  observation signal, not more reweighting of existing losses.
- A clean `loso3_folds` test is only needed after the paper fixes
  which single configuration it wants to claim; do not use
  `rock_garden1` in that claim.

## Artifacts

- `pareto_summary/summary.json`, `pareto_summary/summary.md`
- Updated balanced run archive:
  `within3_balanced_20261221.tar.gz`
- Arm training/eval files:
  `runs/RAW_WITHIN3/within3_balanced_20261221/{ce1_photo,mid}`
- Updated continuation launcher:
  `scripts/train_raw_within3_balanced_continue_cpu_hpc.sbatch`
- Pareto summarizer: `scripts/summarize_within3_pareto.py`
- Zero-training fusion report:
  `../WITHIN3_FUSION_20261221/REPORT.md`
