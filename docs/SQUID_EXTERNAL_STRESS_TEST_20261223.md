# SQUID External Stress Test - 2026-12-23

## Protocol

- Dataset: SQUID, MIT-licensed HuggingFace package.
- Scenes: Katzaa, Michmoret, Nachsholim, Satil.
- Valid synchronized pairs: 50 (13/19/10/8).
- Three seeds: `20261219`, `20261220`, `20261221`.
- Evaluation resize preserves aspect ratio at height 360 with
  per-scene widths `560`, `568`, `568`, and `528`.
- GT is used only for evaluation. No SQUID data is used for training.

## Three-Seed Macro Result

| Metric | `baseline_long` | `w050` | `w075` |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | **0.60797** | 0.62882 | 0.63015 |
| `scaled_abs_rel` | **0.45057** | 0.46752 | 0.46929 |
| `visible_boundary_abs_rel` | **0.49726** | 0.51801 | 0.51998 |
| `projectable_boundary_abs_rel` | **0.42790** | 0.44098 | 0.44270 |
| `scaled_std_ratio` | **1.04032** | 1.07412 | 1.07981 |
| `edge_recall` | **0.72296** | 0.70561 | 0.70489 |
| `texture_leak` | **0.80423** | 0.82496 | 0.83461 |
| `GT<=12m scaled_abs_rel` | **0.30981** | 0.32634 | 0.33157 |

The degradation is present in every seed and scene, and remains after
restricting GT to the model's 12m depth range.

## Controls

- Direct `640x360` resize and preserve-aspect evaluation both rank
  `baseline_long < w050 < w075`; aspect correction improves both
  models but does not remove the external regression.
- On seed `20261219`, static-random hints
  (`scaled_abs_rel = 0.39431`) are close to `w050` (`0.39392`) and
  both are worse than baseline (`0.38722`).
- SQUID TIF inputs are `uint8`, and SIFT geometry checks show mostly
  rectified pairs with median vertical disparity `0.23 px`.

## Interpretation

The FLSea improvement is tied to the FLSea camera and depth regime.
On SQUID, hint-trained models increase relative depth spread and
texture leak while reducing edge recall. The sharper depth maps follow
the wrong edges more often. Both random and tracked hint controls
regress, so the issue is not unique to tracked SIFT selection.

Public SQUID benchmark context: our teacher-free, pretraining-free
baseline reaches raw AbsRel `0.38502`, better than several older
SceneFlow-trained stereo models but far behind large-scale pretrained
methods such as RAFT-Stereo and StereoAdapter-2. The paper should
therefore report SQUID as a limitation and stress test, not as
zero-shot generalization evidence for `tracked_w075`.
