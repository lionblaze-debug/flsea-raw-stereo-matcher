# Unvalidated Tracked Hints - Three-Seed Within-Scene Replication

- Protocol: balanced within-scene temporal, three scenes, three seeds.
- Paired arms: `baseline_long`, validated `temporal_w050`, and
  unvalidated tracked hints.
- All arms use 1000 continuation steps, hint weight `0.50`, warmup 100,
  ramp 200, and the same stage1 checkpoints.

| Metric | `baseline_long` | validated | unvalidated |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | 0.28926 | 0.28412 | **0.28373** |
| `scaled_abs_rel` | 0.62211 | 0.61028 | **0.60565** |
| `visible_boundary_abs_rel` | 0.17913 | 0.17486 | **0.17408** |
| `occluded_boundary_abs_rel` | 0.27119 | 0.26605 | **0.26478** |
| `visible_boundary_gradient_auroc` | 0.55949 | **0.56294** | 0.56144 |
| `texture_leak` | 1.27054 | **1.26328** | 1.26631 |
| `endpoint_error_median_px` | 2.14050 | 2.14428 | **2.13764** |
| `endpoint_hit_at_5px` | 0.95231 | **0.95838** | 0.95733 |

Unvalidated beats baseline on dense, scaled, visible-boundary,
occluded-boundary, AUROC, and endpoint hit@5 metrics in 9/9
scene-seed pairs. Against validated, it improves AbsRel and endpoint
median but loses on texture leak, boundary AUROC, and endpoint hit@5.

Decision:

- Keep validated `temporal_w050` as the final structural-fidelity
  checkpoint.
- Report unvalidated as the simplified mechanism control showing that
  sparse stereo hints, not PnP filtering, are the dominant signal.
- Do not run additional PnP variants.
