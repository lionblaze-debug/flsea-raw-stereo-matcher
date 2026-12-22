# Clean Balanced `ace00` Endpoint Audit - 2026-12-22

## Purpose

Recheck the `ace00` endpoint-specialist arm on the clean
scene-balanced within-scene protocol.

The earlier anchor-CE ablation used old four-fold selection, where
fold3 validation was the contaminated `rock_garden1` scene.
`ace00` (hard-bin anchor CE disabled) had the best endpoint error but
regressed dense structure, so its endpoint advantage needed a clean
matched confirmation.

## Protocol

- Stage1: existing clean balanced stage1 checkpoint for each seed.
- Continuation: 200 steps, learning rate `1e-4`.
- Seeds: `20261219`, `20261220`, `20261221`.
- Scenes: `canyon1`, `canyon2`, `rock_garden2`.
- Test manifest: `within3_temporal/test_eval_valid.jsonl`.
- Compared arms: `baseline`, `ace02`, and `ace00`.
- `ace00` settings:

```text
anchor_weight = 0.1
anchor_ce_ratio = 0.0
photo_weight = 1.0
census_weight = 0.5
contrastive_weight = 0.01
```

Training jobs:

```text
5274377  5274378  5274379  COMPLETED
```

Evaluation jobs:

```text
5275220  5275221  5275222  COMPLETED
```

## Macro Results

Mean over three scenes and three seeds.

| Metric | baseline | ace02 | ace00 |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.42514 | **0.42432** | 0.42672 |
| `dense_score_clean` | **0.29358** | 0.29741 | 0.30100 |
| `scaled_abs_rel` | 0.63577 | 0.62560 | **0.62322** |
| `visible_smooth_abs_rel` | **0.15807** | 0.16704 | 0.17366 |
| `visible_boundary_abs_rel` | **0.18335** | 0.18703 | 0.19112 |
| `occluded_boundary_abs_rel` | 0.28241 | **0.27610** | 0.27937 |
| `projectable_boundary_abs_rel` | **0.19511** | 0.19741 | 0.20126 |
| `visible_boundary_gradient_auroc` | 0.55906 | 0.55848 | **0.56049** |
| `texture_leak` | **1.27663** | 1.30338 | 1.30440 |
| `edge_recall` | **1.02043** | 0.95175 | 0.95590 |
| `endpoint_error_median_px` | 2.14984 | 1.96412 | **1.73462** |
| `endpoint_hit_at_5px` | 0.94108 | **0.95882** | 0.95530 |
| `boundary_endpoint_error_median_px` | 2.20714 | 2.03386 | **1.84763** |
| `boundary_endpoint_hit_at_5px` | 0.90997 | **0.93260** | 0.92892 |

## Paired Endpoint Deltas

`ace00 - baseline`:

```text
endpoint median:          -0.41522 px  (9/9 wins, -19.3%)
boundary endpoint median: -0.35951 px  (9/9 wins, -16.3%)
endpoint hit@5:           +0.01422     (9/9 wins)
boundary endpoint hit@5:  +0.01895     (9/9 wins)
```

`ace00 - ace02`:

```text
endpoint median:          -0.22950 px  (9/9 wins, -11.7%)
boundary endpoint median: -0.18623 px  (9/9 wins, -9.2%)
endpoint hit@5:           -0.00351     (0/9 wins)
boundary endpoint hit@5:  -0.00368     (1/9 wins)
```

`ace00` robustly improves the median endpoint error, but `ace02`
retains slightly higher hit@5 rates.

## Dense Tradeoff

The clean result confirms that disabling hard-bin anchor CE is not a
dense-boundary win:

```text
dense score:              +0.00742 vs baseline
visible smooth:           +0.01560 vs baseline
visible boundary:         +0.00777 vs baseline
projectable boundary:     +0.00615 vs baseline
texture leak:             +0.02777 vs baseline
```

The pre-registered Pareto gate fails:

```text
dense_le_baseline                 false
smooth_le_baseline                false
visible_boundary_le_baseline      false
scaled_absrel_le_baseline         true
endpoint_le_ace02                 true
occluded_le_ace02                 false
texture_le_baseline               false
all_pass                          false
```

## Decision

1. The old endpoint conclusion was contaminated by `rock_garden1`.
   `ace00` is genuinely the strongest median-endpoint arm on the clean
   protocol.
2. The dense-boundary rejection is not contaminated.
   `ace00` worsens dense score, smooth and visible boundary error,
   projected boundary error, and texture leak.
3. Keep `ace00` as an endpoint/occlusion-geometry specialist, not as a
   dense boundary method.
4. Do not launch a new loss search around `ace00`; `ace02` remains the
   better balanced endpoint arm for hit@5 and occluded boundary.

## Artifacts

- `summary.json`
- Evaluation root:
  `runs/RAW_WITHIN3/within3_balanced_20261221/eval_test_valid/ace00`

