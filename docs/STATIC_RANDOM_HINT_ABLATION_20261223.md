# Static Random Semi-Dense Hint Control - 2026-12-23

## Purpose

Determine whether the gain from temporally matchable SIFT hints is
specific to cross-frame trackability or comes mainly from adding
spatially coherent sparse stereo depth hints.

The static control samples uniform random target-frame semi-dense
stereo pixels with the same per-frame point count as the tracked-hint
cache, the same target stereo-depth source, uniform weights, and the
same training budget. It performs no temporal matching and no SIFT
selection.

## Three-Scene Valid-Test Macro

| Metric | `baseline_long` | `tracked` | `static_random` |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.41003 | **0.40082** | 0.40257 |
| `dense_score_clean` | 0.28547 | **0.27998** | 0.28161 |
| `scaled_abs_rel` | 0.61068 | **0.59314** | 0.59634 |
| `visible_boundary_abs_rel` | 0.17627 | **0.17119** | 0.17289 |
| `occluded_boundary_abs_rel` | 0.26829 | **0.26149** | 0.26193 |
| `projectable_boundary_abs_rel` | 0.18689 | **0.18153** | 0.18306 |
| `visible_boundary_gradient_auroc` | 0.56320 | 0.56484 | **0.56513** |
| `texture_leak` | 1.26589 | **1.26253** | 1.26402 |
| `endpoint_error_median_px` | 2.11616 | 2.11586 | **2.11402** |
| `endpoint_hit_at_5px` | 0.95464 | 0.95933 | **0.95946** |

## Interpretation

1. Static random semi-dense points recover most of the gain:
   dense improvement is `-0.00386` static versus `-0.00549` tracked,
   and occluded-boundary improvement is `-0.00636` versus `-0.00680`.
2. Tracked beats static on dense, visible-boundary, and
   occluded-boundary metrics in all three scenes. The tracked
   increment is small (`0.00044` to `0.00170`) and comes from one seed.
3. The supported mechanism hierarchy is: sparse stereo hints first,
   trackability selection second, PnP/cycle verification not
   supported.

## Decision

- Replicate the simplified tracked arm on seeds `20261220` and
  `20261221`.
- If replicated, remove PnP/cycle verification from the final method
  and describe it as training-only trackability-selected sparse stereo
  hints.
