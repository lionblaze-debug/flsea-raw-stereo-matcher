# Framework Re-Audit and `rock_garden1` Contamination Map

Date: 2026-12-21

## Executive Summary

The current raw stereo matcher is mostly internally consistent, but the
audit found several concrete evaluation/training-pipeline issues that
should be fixed before final tables:

1. Evaluation manifests include frames with empty or almost empty GT depth;
   `canyon2` has 17 such frames in its 352-frame test block, and 4 of the
   64 sampled evaluation frames are silently dropped from dense metrics.
2. Balanced sampling is applied before SIFT filtering, so the nominal
   `86 / 85 / 85` train allocation becomes `73 / 85 / 85` prepared frames.
3. Continuation runs reset `best_score` to infinity and do not evaluate the
   initial checkpoint, so a degrading continuation can still save a worse
   `best.pt`.
4. `selection_score_clean` does not include endpoint error, even though
   endpoint geometry is one of the strongest claimed effects.
5. The raw matcher is a stereo-pair model: `source_frames` and `k=2/3`
   triplet entries do not enter the network. This is a scope limitation,
   not a silent bug, but paper text must not describe the model as temporal.
6. The feature and RGB cost-volume branches still differ by approximately
   `1.5 px` in their spatial-center convention.

The old four-fold protocol had:

```text
fold0: train canyon1 + rock_garden1, val rock_garden2, test canyon2
fold1: train canyon1 + rock_garden2, val canyon2,     test rock_garden1
fold2: train canyon2 + rock_garden1, val canyon1,     test rock_garden2
fold3: train canyon2 + rock_garden2, val rock_garden1, test canyon1
```

Therefore:

- `fold1` test results are a `rock_garden1` test result.
- `fold3` validation results and checkpoint selection are a
  `rock_garden1` selection result.
- `fold0/fold2` training include `rock_garden1` images. Because the raw
  matcher uses GT-free SIFT geometry, this is not a GT-label leak, but it
  is still a scene-distribution difference.

The strongest historical rejection that is genuinely contaminated by
`rock_garden1` is `E0C_WEIGHTED_STEREO_FOLD0`: it passed all three fold0
seeds on `canyon2` and was stopped because two fold1 seeds failed on
`rock_garden1`. The strongest underused signal is bidirectional cycle
visibility: its weak fold was `fold3` validation, which is `rock_garden1`;
the three valid scenes give much stronger cycle occlusion AUROC.

## 1. Current Framework Audit

### 1.1 Empty / invalid GT frames are silently dropped at evaluation

`build_eval_records()` only checks that a depth file exists. It does not
check that the depth contains usable pixels.

In the `within3_temporal` test block:

| Scene | Test-block frames | Left depth <100 valid | Right depth <100 valid | Either <100 valid |
| --- | ---: | ---: | ---: | ---: |
| `canyon1` | 568 | 0 | 0 | 0 |
| `canyon2` | 352 | 13 | 12 | 17 |
| `rock_garden2` | 43 | 0 | 0 | 0 |

The bad `canyon2` frames are concentrated at the end of the sequence:

```text
14064, 14070, 14076, 14082, 14088, 14094, 14100,
14106, 14112, 14118, 14124, 14130, 14136
```

Several have literally zero valid LFT depth; `14136` has only 5 valid
left pixels. In the 64-frame canyon2 evaluation sample, 4 frames were
silently dropped (`14040` has poor L/R overlap after undistortion,
`14070/14106/14136` are empty or nearly empty), so the logged
`dense_frames` count is `60/64`, not 64.

Effect on current results:

- All compared arms use the same valid frames, so paired ranking is
  probably still valid.
- Dense sample size and scene composition are slightly uneven across
  scenes.
- The evaluation does not report how many frames were dropped or why.
- The same problem will affect `loso3_folds` held-out `canyon2` splits
  unless the builder filters invalid-depth frames.

Recommended fix:

- Filter val/test records by valid LFT/RGT depth ratio in the protocol
  builder, before `evenly_spaced_rows`.
- Or keep all records but record `skipped_dense_frames` and reasons; final
  tables should assert the same dense frame count for every method.

Follow-up already completed: `test_eval_valid.jsonl` removes the 17
invalid `canyon2` records. Re-evaluating the four balanced arms on the
filtered test set gives essentially the same macro conclusions:

```text
dense_score_clean: baseline 0.29358, ace02 0.29741,
                   ce1_photo 0.29357, mid 0.29444
endpoint median:   baseline 2.1498 px, ace02 1.9641 px
```

`ce1_photo` is now exactly tied with baseline on dense score within
rounding, but it still worsens smooth AbsRel and texture leak, so the
negative Pareto conclusion is unchanged. The filtered results are stored
under `runs/RAW_WITHIN3/within3_balanced_20261221/eval_test_valid`.

### 1.2 Balanced sampling is computed before SIFT filtering

The balanced sampler selects:

```text
train targets: canyon1 86, canyon2 85, rock_garden2 85
val targets:   canyon1 11, canyon2 11, rock_garden2 10
```

After `prepare_raw_frames`, 13 `canyon1` frames lack enough SIFT matches
and are dropped:

```text
prepared train: canyon1 73, canyon2 85, rock_garden2 85
prepared val:   canyon1 11, canyon2 11, rock_garden2 10
```

The current balanced run is therefore only approximately balanced. If
the paper claims scene-balanced sampling, the sampling should be done
after building a per-scene pool of SIFT-valid frames, or the effective
prepared counts should be reported.

### 1.3 Checkpoint-selection bugs and mismatch

`best_score` is initialized to `float("inf")` at the start of every
continuation. The initial checkpoint is not evaluated, so a continuation
that degrades from initialization can still save a worse `best.pt`.
This did not invalidate the recent balanced runs (all valid-history
values improved), but it is a real continuation bug.

`selection_score_clean` is:

```text
0.25 * (
    scaled_abs_rel
  + visible_smooth_abs_rel
  + visible_boundary_abs_rel
  + occluded_boundary_abs_rel
  + (1 - visible_boundary_gradient_auroc)
)
```

It does not include endpoint error or endpoint hit@5. This mismatches
the current result: `ace02` wins validation in 3/3 balanced seeds but
loses dense visible-boundary performance on test. If the paper's primary
claim is endpoint geometry, endpoint metrics should be in selection. If
the primary claim is dense boundary quality, the score should not let
global AbsRel and occlusion dominate it.

Minor related issue: `best.pt` is only saved when endpoint median
`<= 3.0 px`. A dense-improving checkpoint with endpoint median just over
3 px can be discarded.

### 1.4 Feature and RGB cost-volume spatial centers differ

The feature encoder uses two stride-2 convolutions, placing feature cell
`j` near input coordinate `4j`. The RGB branch uses
`F.avg_pool2d(image, 4, 4)`, whose cell center is `4j + 1.5`. Both are
stacked as the two channels of the same cost volume.

For pure horizontal stereo translation the offset often cancels between
target and source. Under calibrated rotation and unequal focal lengths it
can cause a spatial mismatch of about `1.5 px` between the feature and RGB
cost channels. This is an unfixed architecture consistency issue; it is
not proven to be the root cause of the boundary failure, but it is a
plausible contributor to boundary softening.

### 1.5 `rock_garden2` still has a moderate calibration/GT offset

The calibration audit gave:

| Scene | SIFT depth / GT depth | SIFT dx / GT-projected dx | Vertical residual |
| --- | ---: | ---: | ---: |
| `canyon1` | 0.975 | 1.014 | 1.65 px |
| `canyon2` | 1.064 | 0.995 | 1.49 px |
| `rock_garden1` | 1.956 | 0.473 | 8.3 px |
| `rock_garden2` | 1.157 | 0.857 | 1.02 px |

`rock_garden2` is not as broken as `rock_garden1`, but it is not
calibration-neutral either: it has a roughly 16% depth-scale offset and
a 14% disparity-projection offset. This is relevant to its persistent
dense-metric regression and should be reported as a data caveat. It does
not justify silently excluding it without a separate protocol decision.

### 1.6 Old protocol scripts still contain `rock_garden1`

`scripts/build_scene_protocols.py` still builds the old four-fold
protocol with the known bad scene, and many historical sbatch scripts
default to `manifests_protocols/folds`. The clean protocols are:

```text
manifests_protocols/within3_temporal   (rock_garden1 excluded)
manifests_protocols/loso3_folds        (rock_garden1 excluded)
```

Any fresh training/evaluation using the old `folds` or `mixed_stratified`
directory should be explicitly labeled legacy and should not enter the final
paper tables.

### 1.7 Scope clarification: the raw matcher is stereo-pair, not temporal

`train_raw_separate_stereo_matcher.py` reads the target LFT/RGT stereo pair.
It does not read `source_frames` from the temporal triplet manifests. The
bidirectional cycle term is LFT-RGT stereo cycle consistency, not a
temporal cycle.

`k=2/3` triplets are therefore not silently lost temporal supervision;
they duplicate the same target stereo pair. The earlier P8 multi-stride
audit already found that k=2/3 degrades pose scaling and boundary photometric
quality. The current model's claim should be “stereo pair + bidirectional
stereo cycle”, not “multi-frame temporal stereo”.

### 1.8 Separated left/right encoders are not proven superior

The older matched raw-preprocessing audit found that the shared encoder
was at least as good on dense Boundary AbsRel and boundary endpoint error,
while the separate encoder had a small AUROC/texture advantage. The
decision to keep separate encoders is reasonable for independent-camera
processing, but it has not been demonstrated as a reliable gain on the
current three-scene balanced protocol.

### 1.9 Other reproducibility risks

- `train_metrics.jsonl` is opened in append mode; reusing an output
  directory mixes old and new metrics.
- `best.pt` is not an atomic snapshot of a clean, unique run; output
  directories must be fresh.
- Some sbatch scripts do not explicitly check for the existence of the
  initial checkpoint before starting a continuation.

## 2. What Is Verified Clean

The following checks passed:

- No target/source-frame overlap between train, validation, and test in
  `within3_temporal` or `loso3_folds`.
- GT depth is not read in the `include_gt=False` training path.
- SIFT anchor depths come from raw LFT/RGT images plus calibrated geometry,
  not GT depth.
- Camera-matrix scaling is now unified to `scaled_camera_matrix` in the
  main training/evaluation path.
- Undistortion/resize and the calibrated transform direction agree with
  the FLSea YAML geometry on the valid scenes.
- Independent left/right preprocessing and per-image normalization were
  audited; they improve match retention over shared normalization.
- Removing cycle visibility reweighting and decoupling boundary-anchor
  weighting both worsened valid test folds; the current coupling is
  supported by those tests.

## 3. `rock_garden1` Contamination Map

### 3.1 Directly contaminated rejected methods

| Method / audit | What happened | Contamination |
| --- | --- | --- |
| `E0C_WEIGHTED_STEREO_FOLD0` | Passed fold0 3/3 seeds on `canyon2`; stopped after fold1 failed; fold2/fold3 never run | **High**: fold1 test is `rock_garden1` |
| Bidirectional cycle / visibility audit | Cycle occlusion AUROC `0.708 / 0.743 / 0.668 / 0.537` on val folds; fold3 was declared intrinsic failure | **High**: fold3 validation is `rock_garden1`; the three clean scenes are all `0.67-0.74` |
| Multi-signal occlusion audit | Cycle AUROC `0.696 / 0.700 / 0.633 / 0.560`; fold3 declared unresolved | **High**: fold3 validation is `rock_garden1`; clean three-scene cycle mean is about `0.676` |
| `ace00` anchor-CE-off arm | Screen on folds0/3; fold3 selection used `rock_garden1`; endpoint best but dense test regressed on `canyon1` | **Medium**: test scene `canyon1` is valid, but checkpoint selection was on rock1; worth one clean recheck if endpoint priority returns |
| `AGDD+grad` old P8 line | Candidate with fold3 test regression on `canyon1`; val on fold3 is `rock_garden1` | **Medium**: fold3 test valid but selection contaminated; only relevant if returning to P8 architecture |
| HIGHDENSE component attribution | Stage1/2 component screens used val folds0/3; fold3 val is `rock_garden1` | **Low-medium**: final minimal recipe was also confirmed on valid test folds0/2/3, so the recipe stands; individual component rankings may be biased |
| Pseudo-stereo pilot | Main final test was on `rock_garden1` | **Low-medium**: pseudo also lost on mixed validation, so not solely rock1, but final test numbers on rock1 are not clean evidence |

### 3.2 Conclusions that survive excluding `rock_garden1`

These were not rescued by removing rock1 and should stay closed:

- Cost-volume identifiability: valid folds0-2 entropy localization is
  only about `0.55`; MAP worsens directional retention across valid folds.
- E0 pair-level cycle/temporal fusion: on valid test folds0/2/3, cycle
  at pair endpoints is below chance and fusion does not improve frame-z
  parallax.
- E0 local plane gate: valid folds0/2/3 plane-offset AUROC about
  `0.58-0.59`, far below the required `0.70`.
- E0 visibility filter: valid-fold piecewise gain is tiny.
- P3/P4/P9 temporal visibility/attention: hard-boundary signal stays
  near `0.55` or unstable on valid folds.
- E0 anisotropic boundary diffusion: spatial AUC is low on valid folds
  and GT leakage remains high.
- E0 ordered mixture probe: run on fold0, unrelated to rock1.
- E0 residual field / dense correction: fails on multiple valid folds.
- Pseudo-stereo also loses on the mixed validation set and its rendering
  mechanism failed across scenes; the high-resolution/census branches
  fail on fold0 and are unrelated to rock1.
- `ace02` and minimal high-dense recipe: old fourfold includes rock1,
  but both also win valid folds0/2/3; the cross-scene claim still needs a
  clean three-scene `loso3_folds` run.

### 3.3 Clean-scene cycle visibility result

The `BIDIRECTIONAL_VISIBILITY_AUDIT_20261220` report used
`manifests_protocols/folds/fold*/val_eval.jsonl`. The fold-to-scene map is:

```text
fold0 val = rock_garden2
fold1 val = canyon2
fold2 val = canyon1
fold3 val = rock_garden1
```

On the three valid scenes, raw cycle-error occlusion AUROC is:

```text
rock_garden2 0.708
canyon2      0.743
canyon1      0.668
mean         0.706
```

The current raw matcher already uses cycle error as a soft visibility
weight (`floor=0.2`, temperature `0.25`). The old four-fold panel was
what made the signal look conditional, because its only weak fold was
the known bad scene. A clean three-scene re-audit should be done before
deciding whether to:

- keep only the current soft weighting,
- lower the visibility floor / sharpen the weight,
- or add a small visibility head trained on clean GT-free labels.

## 4. Recommended Next Actions

Priority order:

1. **Evaluation integrity fix completed for `within3_temporal`.**
   Added `scripts/filter_eval_manifest_by_depth_validity.py` and produced
   `val_eval_valid.jsonl` / `test_eval_valid.jsonl`:

   ```text
   val:  952 -> 952  (0 rejected)
   test: 963 -> 946  (17 canyon2 tail frames rejected)
   ```

   The exact preprocessing-based validity summary is in
   `manifests_protocols/within3_temporal/eval_depth_validity_summary.json`.
   Apply the same filter to `loso3_folds` before any final cross-scene result.
2. **Continuation checkpoint bug fixed.**
   `train_raw_separate_stereo_matcher.py` now evaluates the initial
   checkpoint before continuation, seeds `best_score` from it, saves the
   initial model as `best.pt` when eligible, and truncates
   `train_metrics.jsonl` at run start instead of appending stale records.
3. **Cycle visibility clean three-scene audit completed.**
   See Section 6 below. The signal is robust on the three clean scenes;
   the previous fold3 failure was the `rock_garden1` validation scene.
   Further utilization (lower visibility floor, sharper weighting, or a
   small visibility head) is now justified on the clean protocol.
4. **Still open: selection objective.**
   `selection_score_clean` still omits endpoint metrics. Decide whether
   the paper's primary claim is dense boundary or endpoint/occlusion,
   then make checkpoint selection match that claim.
5. **Re-test `E0C_WEIGHTED_STEREO_FOLD0` equivalents on clean scenes**
   only if the project wants to reopen the old P8 architecture; an
   equivalent raw-matcher port would be a new experiment, not a bug fix.
6. **Recheck `ace00` under balanced within-scene** only if endpoint and
   occlusion are the main paper claim; do not reopen the entire loss
   search.
7. **Keep the clean protocols strict.**
   Never silently mix old `folds`/`mixed_stratified` results with
   `within3_temporal`/`loso3_folds` results. Mark legacy manifests.

## 5. Evidence Files

- `results/FRAMEWORK_INTERNAL_AUDIT_20261221/REPORT.md`
- `results/FRAMEWORK_FIXES_20261221/REPORT.md`
- `results/E0C_WEIGHTED_STEREO_FOLD0/REPORT.md`
- `results/BIDIRECTIONAL_VISIBILITY_AUDIT_20261220/REPORT.md`
- `results/MULTISIGNAL_OCCLUSION_AUDIT_20261220/REPORT.md`
- `results/COST_VOLUME_IDENTIFIABILITY_AUDIT_20261220/REPORT.md`
- `results/E0_PAIR_MULTISIGNAL_INCREMENTAL_20261220/REPORT.md`
- `results/PSEUDO_STEREO_PILOT_20261220/REPORT.md`
- `results/RAW_ASSET_AUDIT_20261217/REPORT.md`
- `results/RAW_STEREO_PAIRING_AUDIT_20261219/REPORT.md`
- `scripts/train_raw_separate_stereo_matcher.py`
- `arc_depth/raw_stereo_matcher.py`
- `scripts/build_scene_protocols.py`
- `scripts/build_within_scene_protocol.py`
- `scripts/build_loso_protocol.py`

## 6. Clean Three-Scene Cycle Visibility Audit

Files:

- Audit script: `scripts/audit_within3_cycle_visibility.py`
- Manifest: `within3_temporal/test_eval_valid.jsonl`
- Models: balanced within-scene `baseline` and `ace02`
- Seeds: `20261219`, `20261220`, `20261221`
- Frames: 32 evenly spaced test frames per scene (96 frames/run)

All three clean scenes, mean over both arms and all three seeds:

### Occlusion (all valid pixels)

| Metric | Overall mean | `canyon1` | `canyon2` | `rock_garden2` |
| --- | ---: | ---: | ---: | ---: |
| Raw `cycle_error` | **0.669** | 0.660 | 0.721 | 0.626 |
| Within-frame z `cycle_error` | 0.644 | - | - | - |
| Left entropy | 0.591 | - | - | - |
| Combined confidence | 0.662 | - | - | - |

### Occlusion within the GT boundary band

| Metric | Overall mean | `canyon1` | `canyon2` | `rock_garden2` |
| --- | ---: | ---: | ---: | ---: |
| Raw `cycle_error` | **0.653** | 0.621 | 0.700 | 0.637 |

### Visible-boundary localization

Raw cycle error is only `0.546` (`baseline`) / `0.536` (`ace02`) for
visible-boundary vs visible-nonboundary localization. It is therefore an
**occlusion/visibility signal**, not a visible-edge locator. This part of
the original conclusion remains valid.

Per-arm occlusion-all AUROC:

```text
baseline  cycle_error  0.6716
ace02     cycle_error  0.6666
```

The clean-scene result is consistent across scenes and seeds and is much
stronger than the four-fold panel's `fold3=0.537`. The previous “not
universal” conclusion was driven by the `rock_garden1` validation fold.

## 7. Follow-Up Visibility Weighting Intervention

The clean visibility signal was then tested as a conservative
intervention on the balanced within-scene protocol. Starting from the
same stage1 checkpoints and using `ace02` weights otherwise:

| Arm | Visibility floor | Occlusion temperature |
| --- | ---: | ---: |
| `vis_mild` | 0.10 | 0.20 |
| `vis_sharp` | 0.05 | 0.10 |

Both arms fail the occlusion gate on `test_eval_valid.jsonl`:

| Metric | `ace02` | `vis_mild` | `vis_sharp` |
| --- | ---: | ---: | ---: |
| `occluded_boundary_abs_rel` | **0.27610** | 0.27702 | 0.27982 |
| `dense_score_clean` | **0.29741** | 0.29843 | 0.29945 |
| `visible_smooth_abs_rel` | **0.16704** | 0.16980 | 0.17092 |
| `visible_boundary_abs_rel` | **0.18703** | 0.18795 | 0.18885 |
| `endpoint_error_median_px` | 1.96412 | 1.94761 | **1.92008** |
| `texture_leak` | 1.30338 | 1.29828 | 1.29675 |

The signal is therefore useful as an **offline occlusion observation**,
but stronger visibility masking does not improve the occluded-boundary
loss target and worsens dense boundary/smooth errors. Stop this branch.

## 8. `loso3_folds` Evaluation Filtering and Corrupt Depth File

The same depth-validity filter was applied to all three `loso3_folds`
eval manifests:

```text
fold0 (rock_garden2 held out): val 149 -> 149, test 150 -> 150
fold1 (canyon2 held out):      val 1178 -> 1178, test 1178 -> 1161
fold2 (canyon1 held out):      val 1898 -> 1897, test 1899 -> 1899
```

In fold2, the rejected canyon1 validation frame `10578` has a corrupted
LFT depth TIFF (`TiffFileError: corrupted strip cannot be reshaped`).
This frame lies in the canyon1 training block for `within3_temporal`,
but training does not read GT depth, so it does not affect within-scene
training. It does affect any `loso3` evaluation/validation that reads
that manifest; the `*_eval_valid.jsonl` files should be used for the
clean cross-scene stress test.
