# Unvalidated Sparse Stereo Hint Ablation - 2026-12-23

## Purpose

Isolate whether cross-frame PnP and source-depth cycle validation adds
value beyond using temporally matched sparse stereo hints themselves.

Three arms use the same within-scene temporal protocol, seed
`20261219`, stage1 checkpoint, 1000 continuation steps, warmup of 100
steps, ramp of 200 steps, and track-loss weight `0.50`:

- `baseline_long`: no sparse hint loss;
- `validated`: existing P8 cache with PnP RANSAC, source-depth cycle
  checks, and quality weights;
- `unvalidated`: all bidirectional SIFT target/source candidate
  matches with valid target semi-dense stereo depth, no PnP, no
  source-depth cycle check, no quality weighting, uniform per-frame
  point weights, and a cap of 512 points per frame.

## Three-Scene Valid-Test Macro

| Metric | `baseline_long` | `validated` | `unvalidated` |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | 0.28547 | 0.28101 | **0.27998** |
| `scaled_abs_rel` | 0.61068 | 0.59425 | **0.59314** |
| `visible_boundary_abs_rel` | 0.17627 | 0.17221 | **0.17119** |
| `occluded_boundary_abs_rel` | 0.26829 | 0.26261 | **0.26149** |
| `projectable_boundary_abs_rel` | 0.18689 | 0.18254 | **0.18153** |
| `visible_boundary_gradient_auroc` | 0.56320 | 0.56480 | **0.56484** |
| `texture_leak` | 1.26589 | **1.26159** | 1.26253 |
| `endpoint_error_median_px` | 2.11616 | **2.11535** | 2.11586 |
| `endpoint_hit_at_5px` | 0.95464 | 0.95856 | **0.95933** |

Unvalidated is slightly better than validated on dense score, visible
boundary, and occluded boundary in 3/3 scenes, but the differences are
small and come from one seed.

## Interpretation

1. Sparse stereo hints are the effective signal: unvalidated improves
   dense score by `-0.00549` and occluded boundary by `-0.00680` over
   baseline.
2. PnP and source-depth cycle validation do not show a measurable gain
   on this protocol.
3. Together with the wrong-frame and spatial-shuffle controls, this
   supports describing the mechanism as training-only spatially
   coherent sparse stereo-hint supervision.

## Decision

- Do not claim cross-frame PnP/cycle validation as a novel mechanism.
- Do not run additional PnP-validation seeds.
- Keep the existing three-seed within-scene and two-seed LOSO3
  checkpoints unless a simplified production method is desired.
