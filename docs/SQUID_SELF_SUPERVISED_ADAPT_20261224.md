# SQUID GT-Free Self-Supervised Adaptation Screen - 2026-12-24

## Protocol

- Seed: `20261219`; four leave-one-scene-out folds.
- Held-out scene is never used for adaptation.
- Training uses RGB pairs and calibration only, with no SQUID GT.
- GT is used only to evaluate fixed checkpoints at steps `0/10/25`.
- AdamW learning rate `1e-5`, batch size 2, preserve-aspect inputs.
- Dense loss weights: photo `0.10`, census `0.05`, cycle `0.05`,
  smoothness `0.005`.
- Anchored arm adds at most 128 GT-free SIFT anchors per frame:
  one-to-one ratio matches, negative disparity, depth `0.5-12m` from
  `fx * baseline / disparity`, and per-pair vertical residual within
  `2.5 px` of the median.

## Negative Control: Unanchored Dense Adaptation

On fold0, full-model dense adaptation degraded both checkpoints:

```text
baseline scaled AbsRel: 0.22024 -> 0.22247 -> 0.22329 -> 0.22935
w075 scaled AbsRel:     0.23233 -> 0.23589 -> 0.23823 -> 0.24683
```

Training only `cost_net` with frozen encoders still degraded:

```text
baseline scaled AbsRel: 0.22024 -> 0.22373 -> 0.22772
w075 scaled AbsRel:     0.23233 -> 0.23579 -> 0.23932
```

Both controls increased texture leak, showing that dense photometric
feedback sharpens texture rather than geometric boundaries.

## Positive Screen: Target-Domain SIFT Anchors

Four-fold macro results:

| Metric | Model | Step 0 | Step 10 | Step 25 |
| --- | --- | ---: | ---: | ---: |
| `dense_score_clean` | baseline | 0.51979 | 0.51334 | **0.50990** |
|  | w075 | 0.52847 | 0.52168 | **0.51968** |
| `scaled_abs_rel` | baseline | 0.38722 | 0.38269 | **0.37963** |
|  | w075 | 0.39581 | 0.39104 | **0.38885** |
| `visible_boundary_abs_rel` | baseline | 0.41056 | 0.40402 | **0.40093** |
|  | w075 | 0.42009 | 0.41367 | **0.41181** |
| `texture_leak` | baseline | 0.75951 | 0.75148 | **0.74507** |
|  | w075 | 0.78302 | 0.77175 | **0.76072** |
| `edge_recall` | baseline | 0.67426 | 0.67315 | 0.67123 |
|  | w075 | 0.67008 | 0.67486 | **0.68053** |

Per-scene scaled AbsRel:

| Scene | Baseline 0 -> 25 | w075 0 -> 25 |
| --- | ---: | ---: |
| Katzaa | 0.22024 -> 0.21438 | 0.23233 -> 0.22645 |
| Michmoret | 0.37977 -> 0.36950 | 0.38164 -> 0.37096 |
| Nachsholim | 0.28750 -> 0.28097 | 0.29438 -> 0.28888 |
| Satil | 0.66136 -> 0.65367 | 0.67489 -> 0.66910 |

Both models win on 4/4 folds for dense score, scaled AbsRel, visible
boundary, projectable boundary, and texture leak. Edge recall is the
main tradeoff for baseline.

## Decision

- Target-domain calibrated SIFT anchors are a useful GT-free adaptation
  signal.
- Adapted baseline remains better than adapted w075 on SQUID, so this
  does not rescue w075 as the external-transfer method.
- This is a single-seed mechanism screen. Before a paper claim, repeat
  seeds `20261220/20261221` with static-random and no-anchor controls.
