# Method: Calibrated Raw-Stereo Matcher

## 1. Inputs And Preprocessing

The network consumes a synchronized raw LFT/RGT RGB pair. Each image is
independently processed:

1. read raw RGB;
2. apply that camera's intrinsics and distortion model;
3. resize to `360 x 640`;
4. normalize each image independently.

Both cameras therefore keep independent input statistics and encoder
parameters. The stereo transform and per-camera calibrated matrices are
used inside the cost volume.

## 2. Network

`arc_depth.raw_stereo_matcher.SeparateStereoCostVolumeNet` contains:

- an independent `StereoFeatureEncoder` for the left image;
- an independent `StereoFeatureEncoder` for the right image;
- 64 inverse-depth bins from `0.5 m` to `12.0 m`;
- calibrated `warp_cross_camera` sampling for every candidate depth;
- a normalized feature cosine cost channel;
- an RGB absolute-difference cost channel;
- a 3D CNN over the two-channel cost volume;
- normalization and soft-argmin over inverse depth;
- normalized entropy as an auxiliary output.

`forward()` predicts left-to-right depth. `forward_bidirectional()`
also predicts right-to-left depth so L/R cycle consistency and cycle
visibility can be evaluated.

The default feature encoder has outputs at stride 4. The RGB branch is
averaged with kernel `4` and both branches share the calibrated
candidate-depth warp. `input_mode` supports `rgb` and
`rgb_census_contrast`; the balanced experiments use `rgb`.

## 3. Sparse Geometry Anchors

`scripts/audit_raw_stereo_pairing.py` produces SIFT matches and applies
epipolar and calibration constraints. `train_raw_separate_stereo_matcher.py`
triangulates filtered matches into sparse depth anchors and selects up
to `max_points = 256` per frame.

Anchor losses include:

- anchor depth supervision;
- anchor bin cross-entropy;
- log-depth geometry supervision.

Boundary anchors receive a higher sampling weight, while the boundary
neighborhood radius and depth ratio control the local geometric
selection.

## 4. Dense Self-Supervision

The dense objectives include:

- left/right photometric error;
- soft-census error;
- L/R consistency;
- smoothness;
- contrastive cost-volume supervision;
- bidirectional cycle visibility weighting.

For the final `tracked_w075` recipe, the training loop uses
bidirectional SIFT matches between a target left frame and neighboring
left frames, samples valid target semi-dense stereo depth at matched
points, and keeps at most 512 uniformly weighted points per frame. It
applies a frame-centered log-depth smooth-L1 loss with weight `0.75`
after a 100-step warmup and 200-step ramp. No cross-frame PnP or
source-depth cycle filter is used. The inference graph remains the
original pair-only stereo network.

Dense cycle visibility uses both prediction directions and a calibrated
reprojection check. The archived soft visibility parameters are
`dense_visibility_floor = 0.20` and `occlusion_temperature = 0.25` for
the main arms.

## 5. Balanced Within-Scene Protocol

The final clean experiment excludes `rock_garden1` and uses:

```text
scenes: canyon1, canyon2, rock_garden2
train sampling: scene-balanced
validation sampling: scene-balanced
seeds: 20261219, 20261220, 20261221
```

The nominal train budget is `256` targets, allocated equally across
scenes before SIFT filtering. The stage1 run can therefore lose frames
whose matches are too few. This limitation is documented in the
framework re-audit.

The final temporal-track arm uses 1000 continuation steps instead of
the original 200-step schedule.

Stage1 training runs for 400 steps. The final dense arm continues from
the same stage1 checkpoint for 1000 steps at a lower learning rate.
Earlier 200-step screens are archived in
`configs/within3_balanced.json`.

## 6. Evaluation

- Endpoint geometry: sample predicted depth at SIFT anchors and
  reproject into the other camera.
- Dense geometry: evaluate projectable, visible, occluded, smooth, and
  boundary regions on commonly gridded depth maps.
- Boundary diagnostics: GT boundary masks and predicted gradient
  ranking are evaluated offline only.
- Visibility audits: bidirectional cycle error is measured against
  offline visibility masks.

Checkpoints are selected on validation; test metrics are reported after
selection.

