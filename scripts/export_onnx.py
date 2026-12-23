from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.raw_stereo_matcher import SeparateStereoCostVolumeNet


class StereoDepthExport(nn.Module):
    def __init__(self, model: SeparateStereoCostVolumeNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_k: torch.Tensor,
        right_k: torch.Tensor,
        transform: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(
            left,
            right,
            left_k,
            right_k,
            transform,
        )
        size = left.shape[-2:]
        depth = F.interpolate(
            output["depth"],
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        entropy = F.interpolate(
            output["entropy"],
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        return depth, entropy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the tracked-w075 stereo matcher to ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20261224)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]
    model = SeparateStereoCostVolumeNet(
        num_depth_bins=int(config["num_depth_bins"]),
        min_depth=float(config["min_depth"]),
        max_depth=float(config["max_depth"]),
        shared_encoder=bool(config["shared_encoder"]),
        input_mode=str(config["input_mode"]),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    export_model = StereoDepthExport(model).eval()
    left = torch.rand(
        1,
        3,
        args.height,
        args.width,
        dtype=torch.float32,
    )
    right = torch.rand_like(left)
    left_k = torch.tensor(
        [
            [
                [747.906, 0.0, 313.0],
                [0.0, 737.671, 156.0],
                [0.0, 0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )
    right_k = tuple(
        [
            [
                [750.351, 0.0, 296.0],
                [0.0, 738.191, 128.0],
                [0.0, 0.0, 1.0],
            ]
        ]
    )
    right_k = torch.tensor(right_k, dtype=torch.float32)
    transform = torch.tensor(
        [
            [
                [0.99926462, -0.0100306, 0.03700817, -0.3325463],
                [0.00972943, 0.99991814, 0.00830924, 0.02271911],
                [-0.03708849, -0.00794306, 0.99928042, -0.02501207],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )
    inputs = (left, right, left_k, right_k, transform)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            inputs,
            str(args.output),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=[
                "left",
                "right",
                "left_k",
                "right_k",
                "transform",
            ],
            output_names=["depth", "entropy"],
            dynamic_axes=None,
            training=torch.onnx.TrainingMode.EVAL,
            dynamo=False,
            external_data=False,
        )
        torch_depth, torch_entropy = export_model(*inputs)
        torch_depth = torch_depth.cpu().numpy()
        torch_entropy = torch_entropy.cpu().numpy()

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(args.output),
        providers=["CPUExecutionProvider"],
    )
    feed = {
        name: tensor.numpy().astype(np.float32)
        for name, tensor in zip(
            ["left", "right", "left_k", "right_k", "transform"],
            inputs,
        )
    }
    ort_depth, ort_entropy = session.run(None, feed)
    depth_abs = np.abs(torch_depth - ort_depth)
    entropy_abs = np.abs(torch_entropy - ort_entropy)
    verification = {
        "depth_shape": list(ort_depth.shape),
        "entropy_shape": list(ort_entropy.shape),
        "depth_max_abs_error": float(depth_abs.max()),
        "depth_mean_abs_error": float(depth_abs.mean()),
        "entropy_max_abs_error": float(entropy_abs.max()),
        "entropy_mean_abs_error": float(entropy_abs.mean()),
        "depth_allclose_atol_5e-3_rtol_1e-2": bool(
            np.allclose(
                torch_depth,
                ort_depth,
                atol=5e-3,
                rtol=1e-2,
            )
        ),
        "entropy_allclose_atol_5e-3_rtol_1e-2": bool(
            np.allclose(
                torch_entropy,
                ort_entropy,
                atol=5e-3,
                rtol=1e-2,
            )
        ),
    }
    metadata = {
        "model": "tracked_w075 SeparateStereoCostVolumeNet",
        "checkpoint_file": args.checkpoint.name,
        "checkpoint_sha256": sha256(args.checkpoint),
        "onnx_file": args.output.name,
        "onnx_sha256": sha256(args.output),
        "onnx_size_bytes": args.output.stat().st_size,
        "opset": args.opset,
        "model_config": {
            "num_depth_bins": int(config["num_depth_bins"]),
            "min_depth": float(config["min_depth"]),
            "max_depth": float(config["max_depth"]),
            "shared_encoder": bool(config["shared_encoder"]),
            "input_mode": str(config["input_mode"]),
        },
        "inputs": {
            "left": [1, 3, args.height, args.width],
            "right": [1, 3, args.height, args.width],
            "left_k": [1, 3, 3],
            "right_k": [1, 3, 3],
            "transform": [1, 4, 4],
        },
        "input_dtype": "float32",
        "preprocessing": (
            "left/right RGB must be undistorted/rectified, resized to "
            "640x360, and independently per-channel normalized using "
            "the 1st and 99th percentiles of each image; K matrices are "
            "scaled to the inference resolution and transform is in meters"
        ),
        "outputs": {
            "depth": [1, 1, args.height, args.width],
            "entropy": [1, 1, args.height, args.width],
        },
        "depth_unit": "meter",
        "depth_range": [0.5, 12.0],
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "verification": verification,
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
