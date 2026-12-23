# Promoted Tracked-W075 Final Result - 2026-12-23

## Final Recipe

The final pair-only dense method uses training-only left-view tracked
stereo hints:

- bidirectional SIFT matches between target and neighboring left
  frames;
- target semi-dense stereo depth at matched points;
- no cross-frame PnP or source-depth cycle filtering;
- uniform point weights, at most 512 points per frame;
- weighted frame-centered log-depth smooth-L1, weight `0.75`, after a
  100-step warmup and 200-step ramp.

Inference remains the original pair-only calibrated stereo matcher.

## Balanced Within-Scene Protocol

Three scenes, three seeds, valid test manifests, nine scene-seed
pairs:

| Metric | `baseline_long` | old validated `w050` | final `tracked_w075` |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.41677 | 0.40886 | **0.40415** |
| `dense_score_clean` | 0.28926 | 0.28412 | **0.28061** |
| `scaled_abs_rel` | 0.62211 | 0.61028 | **0.60334** |
| `visible_smooth_abs_rel` | 0.15415 | 0.14720 | **0.14382** |
| `visible_boundary_abs_rel` | 0.17913 | 0.17486 | **0.17157** |
| `occluded_boundary_abs_rel` | 0.27119 | 0.26605 | **0.26170** |
| `projectable_boundary_abs_rel` | 0.18984 | 0.18525 | **0.18186** |
| `visible_boundary_gradient_auroc` | 0.55949 | 0.56294 | **0.56382** |
| `texture_leak` | 1.27054 | 1.26328 | **1.26166** |
| `scaled_std_ratio` | 3.04397 | 3.02124 | **3.01458** |
| `endpoint_error_median_px` | **2.14050** | 2.14428 | 2.14458 |
| `endpoint_hit_at_5px` | 0.95231 | 0.95838 | **0.96074** |
| `boundary_endpoint_error_median_px` | 2.18544 | 2.18119 | **2.18085** |
| `boundary_endpoint_hit_at_5px` | 0.92786 | 0.93529 | **0.93862** |

`tracked_w075` beats old validated `w050` on dense score, scaled
AbsRel, visible/occluded/projectable boundaries, AUROC, texture leak,
and endpoint hit@5 in 9/9 scene-seed pairs. Endpoint median is the
only tradeoff (`+0.00030 px` versus old w050).

## Clean LOSO3 Cross-Scene Result

Three held-out scenes, two seeds, six held-out fold-seed pairs:

| Metric | `baseline_long` | old validated `w050` | final `tracked_w075` |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.43169 | 0.42243 | **0.41842** |
| `dense_score_clean` | 0.28548 | 0.27984 | **0.27736** |
| `scaled_abs_rel` | 0.66049 | 0.64409 | **0.63604** |
| `visible_smooth_abs_rel` | 0.15267 | 0.14601 | **0.14388** |
| `visible_boundary_abs_rel` | 0.17797 | 0.17289 | **0.17037** |
| `occluded_boundary_abs_rel` | 0.30561 | 0.29892 | **0.29543** |
| `projectable_boundary_abs_rel` | 0.20611 | 0.20055 | **0.19770** |
| `visible_boundary_gradient_auroc` | 0.56998 | **0.57218** | 0.57204 |
| `texture_leak` | 1.37171 | 1.36458 | **1.36227** |
| `scaled_std_ratio` | 1.82517 | 1.80364 | **1.79397** |
| `endpoint_error_median_px` | **2.09409** | 2.09836 | 2.09935 |
| `endpoint_hit_at_5px` | 0.94559 | **0.95024** | 0.94986 |
| `boundary_endpoint_error_median_px` | 2.10699 | **2.10759** | 2.10859 |
| `boundary_endpoint_hit_at_5px` | 0.92314 | **0.92916** | 0.92891 |

`tracked_w075` beats old validated `w050` on dense score, scaled
AbsRel, smooth depth, all three boundary AbsRel metrics, texture leak,
and std ratio in 5/6 held-out pairs. It beats baseline on dense,
scaled, visible/occluded/projectable boundaries and texture leak in
6/6 pairs. AUROC and endpoint metrics are essentially unchanged from
old w050.

## Final Decision

- Promote `tracked_w075` as the final pair-only dense method.
- Remove PnP/cycle validation from the final method.
- Keep the two-seed clean LOSO3 table and three-seed within-scene
  table as the final robustness evidence.
- Treat endpoint median as the known small tradeoff; `ace00`/`ace02`
  remain specialist references for endpoint median.
