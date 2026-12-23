# Main Negative Results And Decision Gates

## 1. Dense Boundary vs Endpoint Tradeoff

In the clean balanced within-scene protocol:

- `baseline` is stronger on dense boundary and smooth regions;
- `ace02` is stronger on SIFT endpoint error and occluded boundaries;
- no arm passes the pre-registered simultaneous dense-plus-endpoint
  Pareto gate.

Intermediate arms `ce1_photo` and `mid` remain between the two regimes
and do not dominate either endpoint.

## 2. Longer-Budget Control Succeeds

The original 400 + 200 step raw-stereo schedule was materially
under-trained. Extending the same baseline loss to 1000 continuation
steps produced a positive three-seed result:

```text
dense_score_clean:       0.29358 -> 0.28926
scaled_abs_rel:          0.63577 -> 0.62211
visible boundary AbsRel: 0.18335 -> 0.17913
occluded boundary AbsRel: 0.28241 -> 0.27119
endpoint hit@5:          0.94108 -> 0.95231
```

`baseline_long` becomes the new dense reference. Training budget was a
real confound in the earlier stereo-vs-P8 dense comparison, although
longer training alone still does not reach P8 dense boundary accuracy.

## 3. Training-Only Track-Depth Supervision Succeeds

The raw matcher can borrow P8 temporal-track depth as a training-only
scale-free loss while keeping pair-only inference unchanged. Across
three seeds and scenes:

```text
dense_score_clean:       0.28926 -> 0.28412
scaled_abs_rel:          0.62211 -> 0.61028
visible boundary AbsRel: 0.17913 -> 0.17486
occluded boundary AbsRel: 0.27119 -> 0.26605
endpoint hit@5:          0.95231 -> 0.95838
```

All three scenes improve on dense score, visible boundary, and
occluded boundary. The final weight is `0.50`.

Mechanism controls show:

- real tracks beat spatial-shuffled tracks, so spatially coherent
  depth structure matters;
- wrong-frame tracks retain most of the dense gain, so exact same-frame
  temporal correspondence is not required;
- wrong-frame hurts texture leak and endpoint slightly relative to real
  tracks.

The promoted method is `baseline_long_temporal_w050`; its mechanism is
best described as spatially coherent track-depth supervision.

### 3.1 PnP Validation Does Not Add Measurable Value

A same-seed, same-stage1, same-budget isolation compared the
validated P8 hint cache with all temporally matched SIFT candidates
using target semi-dense stereo depth but no PnP, no source-depth
cycle check, and uniform weights:

```text
dense_score_clean:       0.28547 baseline -> 0.28101 validated -> 0.27998 unvalidated
visible boundary AbsRel: 0.17627 baseline -> 0.17221 validated -> 0.17119 unvalidated
occluded boundary AbsRel:0.26829 baseline -> 0.26261 validated -> 0.26149 unvalidated
```

Unvalidated is slightly better than validated on all primary
dense/boundary metrics in all three scenes, while the difference is
small and single-seed. The supported conclusion is that sparse
stereo hints and their spatial coherence drive the gain; PnP/cycle
verification is not supported as a separate novelty.

### 3.2 Static Random Hints Recover Most Of The Gain

A static control sampled uniform random target-frame semi-dense
stereo pixels with per-frame counts matched exactly to the tracked
hint cache, the same depth source, uniform weights, and no temporal
matching:

```text
dense_score_clean:       0.28547 baseline -> 0.28161 static -> 0.27998 tracked
visible boundary AbsRel: 0.17627 baseline -> 0.17289 static -> 0.17119 tracked
occluded boundary AbsRel:0.26829 baseline -> 0.26193 static -> 0.26149 tracked
```

Static random hints recover most of the gain, showing that sparse
stereo geometry is the primary signal. Tracked selection adds a small
consistent improvement in all three scenes, but that increment is
being replicated on additional seeds before becoming a headline
claim.

The simplified unvalidated arm was subsequently replicated on all
three seeds. It beats baseline on dense, scaled, visible-boundary,
occluded-boundary, boundary AUROC, and endpoint hit@5 metrics in 9/9
scene-seed pairs. Against validated, it is a tradeoff: better AbsRel
and endpoint median, worse texture leak, boundary AUROC, and endpoint
hit@5. Keep validated `temporal_w050` as the final checkpoint and
treat unvalidated as the simpler mechanism control.

## 4. Two-Seed Cross-Scene LOSO3 Passes All Six Pairs

On the clean three-fold LOSO3 protocol with two seeds,
`temporal_w050` improves over `baseline_long`:

```text
dense_score_clean:       0.28548 -> 0.27984
scaled_abs_rel:          0.66049 -> 0.64409
visible boundary AbsRel: 0.17797 -> 0.17289
occluded boundary AbsRel:0.30561 -> 0.29892
endpoint hit@5:          0.94559 -> 0.95024
```

The dense and primary boundary gains are positive on 6/6 held-out
fold-seed pairs. Endpoint median changes by a small `+0.00428 px`.
This is sufficient as the scene-isolated generalization evidence.

## 5. `ace00` Endpoint Specialist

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

## 6. Stronger Cycle-Visibility Weighting Fails

The cycle signal is a valid occlusion observation, but stronger
visibility reweighting does not help the dense objective:

- `vis_mild`: occluded-boundary AbsRel and dense metrics worsen
  relative to `ace02`;
- `vis_sharp`: degradation grows monotonically;
- endpoint error improves slightly, but dense structure regresses.

The branch was stopped. Do not train a new visibility head or lower the
visibility floor further.

## 7. Zero-Training Dense Fusion Fails

Dense log-depth fusion between P8 and the raw matcher is worse than P8
alone on all measured dense regions. Endpoint fusion is worse than the
raw matcher alone. The two models have complementary metric profiles
but are not directly ensemblable.

## 8. Structural Fusion Information Gate

Before inserting raw internal evidence into P8, a cross-scene
incrementality audit compared:

```text
base: p8_gradient + texture
added: raw entropy + peak confidence + cycle error
       + GT-free scale-aligned raw/P8 disagreement + raw gradient
```

For P8 boundary compression (`directional retention < 0.5`):

```text
all boundaries:     AUROC 0.70493 -> 0.70478
visible boundaries: AUROC 0.70996 -> 0.70911
```

The largest positive delta was only `+0.00042`; visible-boundary
deltas were negative and scene directions were inconsistent. The gate
failed. Do not train structural fusion from the current raw evidence;
it is redundant with P8 gradient and texture for this target.

## 9. Framework Audits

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

## 10. Protocol Limitation

The balanced current-repository experiments use a within-scene temporal
split. They are not scene-isolated leave-one-scene-out experiments.
Cross-line endpoint comparisons against old P8 checkpoints therefore
cannot prove architectural generalization to unseen scenes.

## 11. Current Decision

Stop dense fusion, stronger visibility weighting, and additional
output-head tuning. Keep the raw stereo line as a strong calibrated
sparse endpoint/occlusion auditor and as evidence that pairwise
geometry does not automatically provide dense boundary ownership.

