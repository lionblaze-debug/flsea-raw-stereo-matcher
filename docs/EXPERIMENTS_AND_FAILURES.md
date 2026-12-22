# Main Negative Results And Decision Gates

## 1. Dense Boundary vs Endpoint Tradeoff

In the clean balanced within-scene protocol:

- `baseline` is stronger on dense boundary and smooth regions;
- `ace02` is stronger on SIFT endpoint error and occluded boundaries;
- no arm passes the pre-registered simultaneous dense-plus-endpoint
  Pareto gate.

Intermediate arms `ce1_photo` and `mid` remain between the two regimes
and do not dominate either endpoint.

## 2. `ace00` Endpoint Specialist

The hard-bin anchor-CE-off arm was re-tested on the clean balanced
protocol without `rock_garden1` selection. It robustly improves
endpoint median error:

```text
baseline: 2.14984 px
ace02:    1.96412 px
ace00:    1.73462 px
```

It wins endpoint median in 9/9 pairs against baseline and ace02, but
worsens dense score, visible smooth/boundary AbsRel, projectable
boundary AbsRel, and texture leak. The Pareto gate fails. Keep
`ace00` only as an endpoint/occlusion-geometry specialist.

## 3. Stronger Cycle-Visibility Weighting Fails

The cycle signal is a valid occlusion observation, but stronger
visibility reweighting does not help the dense objective:

- `vis_mild`: occluded-boundary AbsRel and dense metrics worsen
  relative to `ace02`;
- `vis_sharp`: degradation grows monotonically;
- endpoint error improves slightly, but dense structure regresses.

The branch was stopped. Do not train a new visibility head or lower the
visibility floor further.

## 4. Zero-Training Dense Fusion Fails

Dense log-depth fusion between P8 and the raw matcher is worse than P8
alone on all measured dense regions. Endpoint fusion is worse than the
raw matcher alone. The two models have complementary metric profiles
but are not directly ensemblable.

## 5. Framework Audits

The 2026-12-21 audits identified concrete pipeline issues:

- empty or nearly empty GT frames in an older test manifest;
- balanced sampling applied before SIFT filtering;
- continuation checkpoint selection initialized `best_score` incorrectly;
- dense evaluation filtered by SIFT success in an older path;
- scaled dense metrics hide global metric-scale bias;
- training, triangulation, and visibility paths used slightly different
  camera-matrix conventions;
- feature and RGB cost branches had a small spatial-center mismatch.

Fixes and re-evaluations are retained in `docs/FRAMEWORK_FIXES_20261221.md`.
The final `test_eval_valid.jsonl` removes 17 invalid canyon2 frames.

## 6. Protocol Limitation

The balanced current-repository experiments use a within-scene temporal
split. They are not scene-isolated leave-one-scene-out experiments.
Cross-line endpoint comparisons against old P8 checkpoints therefore
cannot prove architectural generalization to unseen scenes.

## 7. Current Decision

Stop dense fusion, stronger visibility weighting, and additional
output-head tuning. Keep the raw stereo line as a strong calibrated
sparse endpoint/occlusion auditor and as evidence that pairwise
geometry does not automatically provide dense boundary ownership.

