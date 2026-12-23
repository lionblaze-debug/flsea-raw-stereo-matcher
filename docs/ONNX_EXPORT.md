# ONNX Export

## Artifact

`onnx/tracked_w075_seed20261219_depth.onnx`

- architecture: independent-encoder `SeparateStereoCostVolumeNet`;
- checkpoint: final `tracked_w075`, seed `20261219`;
- opset: 17;
- size: about 26.3 MiB;
- numerical check: PyTorch vs ONNX Runtime mean depth error
  `6.60e-5 m`, maximum `2.47 mm`.

## Interface

```text
inputs:
  left:      float32[1, 3, 360, 640]
  right:     float32[1, 3, 360, 640]
  left_k:    float32[1, 3, 3]
  right_k:   float32[1, 3, 3]
  transform: float32[1, 4, 4], left-to-right transform in meters

outputs:
  depth:     float32[1, 1, 360, 640], meters in [0.5, 12.0]
  entropy:   float32[1, 1, 360, 640], normalized cost entropy
```

Preprocessing is part of the interface:

1. undistort or rectify each image using the calibrated camera model;
2. resize to `640x360`;
3. normalize each image channel independently using its 1st and 99th
   percentiles;
4. scale `left_k/right_k` to `640x360` and express `transform`
   translation in meters.

## Runtime Example

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "onnx/tracked_w075_seed20261219_depth.onnx",
    providers=["CPUExecutionProvider"],
)
depth, entropy = session.run(
    None,
    {
        "left": left_nchw_float32,
        "right": right_nchw_float32,
        "left_k": left_k_float32,
        "right_k": right_k_float32,
        "transform": transform_float32,
    },
)
```

The exported model has fixed `360x640` image inputs.

## Export

```bash
python scripts/export_onnx.py \
  --checkpoint /path/to/best.pt \
  --output onnx/tracked_w075_seed20261219_depth.onnx
```
