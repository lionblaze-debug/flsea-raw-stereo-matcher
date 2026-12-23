# Right-View Trackable Stereo Hint Audit - 2026-12-23

## Construction

The right-view hint cache mirrors the simplified unvalidated left
pipeline without PnP:

1. calibrated left/right SIFT stereo anchors establish right-view
   sparse depths;
2. bidirectional right-target/right-neighbor SIFT matches select
   trackable target points;
3. color-guided inverse-depth propagation maps nearby stereo anchors
   to those points;
4. per-frame counts are matched to the left hint budget up to 512
   points, with uniform point weights.

The cache is built at the network input resolution `360 x 640`.

## Coverage And GT Audit

Four-thousand-five-hundred-thirteen within-scene targets were
attempted:

- saved: 4,093;
- missing left hint: 238;
- too few right stereo anchors: 182;
- at least 8 right hint points: 4,004 frames.

The actual seed-19 raw-stereo training set has full right-view
coverage:

```text
left hints:  240/240 frames, 63,016 points
right hints: 240/240 frames, 47,825 points
```

RGT GT audit:

| Statistic | Value |
| --- | ---: |
| audited frames | 3,856 |
| depth Spearman median | 0.96056 |
| affine AbsRel median | 0.02588 |
| depth-ratio median | 1.01426 |
| saved right hints median | 178 |
| left reference hints median | 253 |
| right anchor count median | 248 |

Gate:

- Spearman median `>= 0.80`: pass;
- affine AbsRel median `<= 0.15`: pass.

The right hints are therefore reliable enough for a controlled
training experiment.
