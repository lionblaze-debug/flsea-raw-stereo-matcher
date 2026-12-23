from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.raw_stereo import normalize_independently
from arc_depth.raw_stereo_matcher import SeparateStereoCostVolumeNet
from audit_stereo_visibility_boundary import scaled_camera_matrix
from train_raw_separate_stereo_matcher import evaluate_clean_matcher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot evaluation of FLSea raw stereo on SQUID"
    )
    parser.add_argument("--squid-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument(
        "--max-frames-per-scene",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--preserve-aspect",
        action="store_true",
        help=(
            "Resize each scene to height H while choosing the nearest "
            "multiple-of-8 width that preserves the source aspect ratio."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def load_rgb_resized(path: Path, width: int, height: int) -> np.ndarray:
    image = tifffile.imread(str(path))
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.shape[2] == 4:
        image = image[..., :3]
    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32) / 255.0
    return normalize_independently(image).astype(np.float32)


def load_depth_resized(path: Path, width: int, height: int) -> np.ndarray:
    depth = np.load(path, allow_pickle=True).astype(np.float32)
    depth = cv2.resize(
        depth,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    return np.nan_to_num(
        depth,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)


class SquidDataset(Dataset):
    def __init__(
        self,
        frames: list[tuple[Path, Path, Path, Path]],
        width: int,
        height: int,
    ) -> None:
        self.frames = frames
        self.width = int(width)
        self.height = int(height)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        left_path, right_path, left_depth_path, right_depth_path = (
            self.frames[index]
        )
        left = load_rgb_resized(
            left_path,
            self.width,
            self.height,
        )
        right = load_rgb_resized(
            right_path,
            self.width,
            self.height,
        )
        gt_depth = load_depth_resized(
            left_depth_path,
            self.width,
            self.height,
        )
        gt_right_depth = load_depth_resized(
            right_depth_path,
            self.width,
            self.height,
        )
        return {
            "left": torch.from_numpy(left.transpose(2, 0, 1)),
            "right": torch.from_numpy(right.transpose(2, 0, 1)),
            "points_left": torch.zeros((1, 2), dtype=torch.float32),
            "points_right": torch.zeros((1, 2), dtype=torch.float32),
            "depth": torch.zeros((1,), dtype=torch.float32),
            "weight": torch.zeros((1,), dtype=torch.float32),
            "boundary": torch.zeros((1,), dtype=torch.bool),
            "gt_depth": torch.from_numpy(gt_depth)[None],
            "gt_right_depth": torch.from_numpy(
                gt_right_depth
            )[None],
        }


def parse_calibration(path: Path) -> dict:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    p0 = np.asarray(
        [float(x) for x in values["P0"].split()],
        dtype=np.float64,
    ).reshape(4, 3).T
    p1 = np.asarray(
        [float(x) for x in values["P1"].split()],
        dtype=np.float64,
    ).reshape(4, 3).T
    baseline = float(values["baseline"])
    return {
        "P0": p0,
        "P1": p1,
        "baseline": baseline,
    }


def standard_depth_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float | None]:
    mask = (
        valid
        & np.isfinite(prediction)
        & np.isfinite(target)
        & (prediction > 1e-6)
        & (target > 1e-6)
    )
    if int(mask.sum()) < 100:
        return {
            "abs_rel": None,
            "sq_rel": None,
            "rmse": None,
            "rmse_log": None,
            "delta1": None,
            "delta2": None,
            "delta3": None,
        }

    def compute(pred: np.ndarray) -> dict[str, float]:
        p = pred[mask].astype(np.float64)
        t = target[mask].astype(np.float64)
        diff = p - t
        ratio = np.maximum(p / t, t / p)
        return {
            "abs_rel": float(np.mean(np.abs(diff) / t)),
            "sq_rel": float(np.mean((diff * diff) / t)),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
            "rmse_log": float(
                np.sqrt(
                    np.mean(
                        (
                            np.log(np.maximum(p, 1e-8))
                            - np.log(np.maximum(t, 1e-8))
                        )
                        ** 2
                    )
                )
            ),
            "delta1": float(np.mean(ratio < 1.25)),
            "delta2": float(np.mean(ratio < 1.25**2)),
            "delta3": float(np.mean(ratio < 1.25**3)),
        }

    raw = compute(prediction)
    scale = float(
        np.median(target[mask] / prediction[mask])
    )
    scaled = compute(prediction * scale)
    result = {
        f"raw_{key}": value for key, value in raw.items()
    }
    result.update(
        {f"scaled_{key}": value for key, value in scaled.items()}
    )
    result["scale"] = scale
    return result


def evaluate_standard(
    model: SeparateStereoCostVolumeNet,
    loader: DataLoader,
    left_k: torch.Tensor,
    right_k: torch.Tensor,
    transform: torch.Tensor,
    device: torch.device,
) -> dict[str, float | None]:
    rows = []
    rows_le_12 = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            gt = batch["gt_depth"][0, 0].cpu().numpy()
            gt_right = batch["gt_right_depth"][0, 0].cpu().numpy()
            output = model(
                left,
                right,
                left_k,
                right_k,
                transform,
            )
            depth_full = F.interpolate(
                output["depth"],
                size=gt.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            prediction = depth_full[0, 0].cpu().numpy()
            valid = (
                np.isfinite(gt)
                & (gt > 0)
                & np.isfinite(gt_right)
                & (gt_right > 0)
            )
            rows.append(
                standard_depth_metrics(
                    prediction,
                    gt,
                    valid,
                )
            )
            rows_le_12.append(
                standard_depth_metrics(
                    prediction,
                    gt,
                    valid & (gt <= 12.0),
                )
            )
    keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if value is not None and np.isfinite(value)
        }
    )
    summary = {}
    for key in keys:
        values = [float(row[key]) for row in rows]
        summary[key] = float(np.mean(values))
    summary_le_12 = {}
    for key in keys:
        values = [
            float(row[key])
            for row in rows_le_12
            if row.get(key) is not None
            and np.isfinite(row[key])
        ]
        summary_le_12[key] = (
            float(np.mean(values)) if values else None
        )
    return {
        "all": summary,
        "gt_le_12": summary_le_12,
    }


def find_frames(scene_root: Path) -> list[tuple[Path, Path, Path, Path]]:
    left_root = scene_root / "imgs" / "image_02" / "data"
    right_root = scene_root / "imgs" / "image_03" / "data"
    depth_left_root = scene_root / "imgs" / "depth_02" / "data"
    depth_right_root = scene_root / "imgs" / "depth_03" / "data"
    frames = []
    for left in sorted(left_root.glob("*.tif")):
        stem = left.stem
        candidates = [
            right_root / f"{stem}.tif",
            depth_left_root / f"{stem}.npy",
            depth_right_root / f"{stem}.npy",
        ]
        if all(path.exists() for path in candidates):
            frames.append(
                (left, candidates[0], candidates[1], candidates[2])
            )
    return frames


def mean_dicts(rows: list[dict]) -> dict:
    keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float)) and value is not None
        }
    )
    return {
        key: float(
            np.mean([float(row[key]) for row in rows])
        )
        for key in keys
    }


def main() -> int:
    args = parse_args()
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )
    config = checkpoint.get("config", {})
    input_mode = str(config.get("input_mode", "rgb"))
    model = SeparateStereoCostVolumeNet(
        num_depth_bins=int(config.get("num_depth_bins", 64)),
        min_depth=float(config.get("min_depth", 0.5)),
        max_depth=float(config.get("max_depth", 12.0)),
        shared_encoder=bool(config.get("shared_encoder", False)),
        input_mode=input_mode,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    scene_results = {}
    for scene_dir in sorted(args.squid_root.glob("*")):
        if not scene_dir.is_dir():
            continue
        frames = find_frames(scene_dir)
        if not frames:
            continue
        if args.max_frames_per_scene > 0:
            frames = frames[: args.max_frames_per_scene]
        calibration = parse_calibration(
            scene_dir / "calib.txt"
        )
        sample = cv2.imread(str(frames[0][0]), cv2.IMREAD_UNCHANGED)
        if sample is None:
            sample = tifffile.imread(str(frames[0][0]))
        source_height, source_width = sample.shape[:2]
        scene_width = args.width
        if args.preserve_aspect:
            ideal_width = (
                float(source_width)
                * float(args.height)
                / float(source_height)
            )
            scene_width = max(8, int(round(ideal_width / 8.0)) * 8)
        left_k_np = scaled_camera_matrix(
            calibration["P0"][:, :3],
            source_width,
            source_height,
            scene_width,
            args.height,
        )
        right_k_np = scaled_camera_matrix(
            calibration["P1"][:, :3],
            source_width,
            source_height,
            scene_width,
            args.height,
        )
        transform_np = np.eye(4, dtype=np.float64)
        transform_np[0, 3] = -float(
            calibration["baseline"]
        )
        dataset = SquidDataset(
            frames,
            scene_width,
            args.height,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        left_k = torch.from_numpy(
            left_k_np.astype(np.float32)
        )[None].to(device)
        right_k = torch.from_numpy(
            right_k_np.astype(np.float32)
        )[None].to(device)
        transform = torch.from_numpy(
            transform_np.astype(np.float32)
        )[None].to(device)
        scene_eval_args = argparse.Namespace(
            width=scene_width,
            height=args.height,
        )
        clean = evaluate_clean_matcher(
            model,
            loader,
            scene_eval_args,
            left_k,
            right_k,
            transform,
            left_k_np.astype(np.float32),
            right_k_np.astype(np.float32),
            transform_np.astype(np.float32),
            device,
        )
        standard = evaluate_standard(
            model,
            loader,
            left_k,
            right_k,
            transform,
            device,
        )
        scene_results[scene_dir.name] = {
            "frames": len(frames),
            "source_width": int(source_width),
            "source_height": int(source_height),
            "width": int(scene_width),
            "height": int(args.height),
            "fx": float(calibration["P0"][0, 0]),
            "fy": float(calibration["P0"][1, 1]),
            "baseline": float(calibration["baseline"]),
            "clean": clean,
            "standard": standard,
        }

    # Macro-average metrics across scenes. Some optional clean metrics can
    # be None on a scene, so average only valid numeric values.
    macro_clean_keys = sorted(
        {
            key
            for result in scene_results.values()
            for key, value in result["clean"].items()
            if value is not None
            and isinstance(value, (int, float))
            and np.isfinite(float(value))
        }
    )
    macro_clean = {
        key: float(
            np.mean(
                [
                    float(result["clean"][key])
                    for result in scene_results.values()
                    if result["clean"].get(key) is not None
                    and np.isfinite(
                        float(result["clean"][key])
                    )
                ]
            )
        )
        for key in macro_clean_keys
    }
    macro_standard = {
        group: mean_dicts(
            [
                result["standard"][group]
                for result in scene_results.values()
            ]
        )
        for group in ("all", "gt_le_12")
    }
    output = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint.get("step"),
        "input_mode": input_mode,
        "height": args.height,
        "width": "per-scene" if args.preserve_aspect else args.width,
        "preserve_aspect": bool(args.preserve_aspect),
        "scenes": scene_results,
        "macro": {
            "clean": macro_clean,
            "standard": macro_standard,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "scenes": {
                    name: result["frames"]
                    for name, result in scene_results.items()
                },
                "macro_clean": macro_clean,
                "macro_standard": macro_standard,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
