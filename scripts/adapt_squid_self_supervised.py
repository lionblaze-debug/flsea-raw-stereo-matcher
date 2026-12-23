from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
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

from arc_depth.camera_model import warp_cross_camera
from arc_depth.mono import (
    census_error,
    photometric_error,
    smoothness_loss,
)
from arc_depth.raw_stereo_matcher import SeparateStereoCostVolumeNet
from audit_stereo_visibility_boundary import scaled_camera_matrix
from eval_squid_zero_shot import (
    SquidDataset,
    evaluate_standard,
    find_frames,
    load_rgb_resized,
    mean_dicts,
    parse_calibration,
)
from train_raw_separate_stereo_matcher import (
    anchor_loss,
    evaluate_clean_matcher,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Short GT-free self-supervised adaptation on SQUID with "
            "leave-one-scene-out evaluation."
        )
    )
    parser.add_argument("--squid-root", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Model checkpoint in NAME=/absolute/path/best.pt form.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=str, default="0,1,2,3")
    parser.add_argument(
        "--eval-steps",
        type=str,
        default="0,10,20,50,100",
    )
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--eval-max-frames", type=int, default=0)
    parser.add_argument(
        "--trainable",
        choices=("all", "cost_net"),
        default="all",
    )
    parser.add_argument(
        "--anchor-mode",
        choices=("none", "sift"),
        default="none",
    )
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--max-anchors", type=int, default=128)
    parser.add_argument("--anchor-ce-ratio", type=float, default=1.0)
    parser.add_argument(
        "--anchor-log-depth-ratio",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def parse_checkpoint_specs(
    specs: list[str],
) -> list[tuple[str, Path]]:
    parsed = []
    names = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(
                f"checkpoint must be NAME=/path: {spec}"
            )
        name, value = spec.split("=", 1)
        name = name.strip()
        if not name or name in names:
            raise ValueError(f"invalid duplicate model name: {name}")
        names.add(name)
        parsed.append((name, Path(value)))
    return parsed


def parse_int_list(value: str) -> list[int]:
    values = sorted(
        {int(item.strip()) for item in value.split(",") if item.strip()}
    )
    if not values or values[0] < 0:
        raise ValueError("integer list must be non-negative")
    return values


def scene_size(
    frames: list[tuple[Path, Path, Path, Path]],
    height: int,
) -> tuple[int, int, int]:
    sample = cv2.imread(str(frames[0][0]), cv2.IMREAD_UNCHANGED)
    if sample is None:
        import tifffile

        sample = tifffile.imread(str(frames[0][0]))
    source_height, source_width = sample.shape[:2]
    ideal_width = (
        float(source_width) * float(height) / float(source_height)
    )
    width = max(8, int(round(ideal_width / 8.0)) * 8)
    return int(width), int(source_width), int(source_height)


@dataclass
class AdaptScene:
    name: str
    width: int
    left_k: torch.Tensor
    right_k: torch.Tensor
    transform: torch.Tensor
    inverse_transform: torch.Tensor
    images: list[tuple[torch.Tensor, torch.Tensor]]
    anchors: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]


class CachedDataset(Dataset):
    def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.items[index]


def build_adapt_scene(
    scene_dir: Path,
    frames: list[tuple[Path, Path, Path, Path]],
    height: int,
    anchor_mode: str,
    max_anchors: int,
) -> AdaptScene:
    width, source_width, source_height = scene_size(frames, height)
    calibration = parse_calibration(scene_dir / "calib.txt")
    left_k_np = scaled_camera_matrix(
        calibration["P0"][:, :3],
        source_width,
        source_height,
        width,
        height,
    )
    right_k_np = scaled_camera_matrix(
        calibration["P1"][:, :3],
        source_width,
        source_height,
        width,
        height,
    )
    transform_np = np.eye(4, dtype=np.float32)
    transform_np[0, 3] = -float(calibration["baseline"])
    transform = torch.from_numpy(transform_np)
    inverse_transform = torch.linalg.inv(transform)
    images = []
    anchors = []
    fx = float(left_k_np[0, 0])
    baseline = float(calibration["baseline"])
    for left_path, right_path, _, _ in frames:
        left = load_rgb_resized(left_path, width, height)
        right = load_rgb_resized(right_path, width, height)
        images.append(
            (
                torch.from_numpy(left.transpose(2, 0, 1)),
                torch.from_numpy(right.transpose(2, 0, 1)),
            )
        )
        if anchor_mode == "sift":
            anchors.append(
                extract_sift_anchors(
                    left_path,
                    right_path,
                    width,
                    height,
                    fx,
                    baseline,
                    max_anchors,
                )
            )
        else:
            anchors.append(
                (
                    torch.zeros((max_anchors, 2)),
                    torch.zeros((max_anchors, 2)),
                    torch.zeros((max_anchors,)),
                    torch.zeros((max_anchors,)),
                )
            )
    return AdaptScene(
        name=scene_dir.name,
        width=width,
        left_k=torch.from_numpy(left_k_np.astype(np.float32))[None],
        right_k=torch.from_numpy(right_k_np.astype(np.float32))[None],
        transform=transform[None],
        inverse_transform=inverse_transform[None],
        images=images,
        anchors=anchors,
    )


def load_gray_resized_u8(
    path: Path,
    width: int,
    height: int,
) -> np.ndarray:
    image = tifffile.imread(str(path))
    if image.ndim == 2:
        gray = image.astype(np.float32)
    else:
        channels = image[..., :3].astype(np.float32)
        gray = (
            0.299 * channels[..., 0]
            + 0.587 * channels[..., 1]
            + 0.114 * channels[..., 2]
        )
    if float(np.nanmax(gray)) <= 1.5:
        gray = gray * 255.0
    gray = np.nan_to_num(gray, nan=0.0, posinf=255.0, neginf=0.0)
    gray = np.clip(gray, 0.0, 255.0).astype(np.uint8)
    return cv2.resize(
        gray,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def extract_sift_anchors(
    left_path: Path,
    right_path: Path,
    width: int,
    height: int,
    fx: float,
    baseline: float,
    max_anchors: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    left = load_gray_resized_u8(left_path, width, height)
    right = load_gray_resized_u8(right_path, width, height)
    sift = cv2.SIFT_create(nfeatures=1600)
    left_keypoints, left_desc = sift.detectAndCompute(left, None)
    right_keypoints, right_desc = sift.detectAndCompute(right, None)
    candidates = []
    if left_desc is not None and right_desc is not None:
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for pair in matcher.knnMatch(left_desc, right_desc, k=2):
            if len(pair) != 2:
                continue
            first, second = pair
            if first.distance >= 0.78 * second.distance:
                continue
            candidates.append(
                (
                    float(first.distance),
                    int(first.queryIdx),
                    int(first.trainIdx),
                )
            )
    candidates.sort()
    used_left = set()
    used_right = set()
    filtered = []
    for distance, left_index, right_index in candidates:
        if (
            left_index in used_left
            or right_index in used_right
        ):
            continue
        left_point = np.asarray(
            left_keypoints[left_index].pt,
            dtype=np.float32,
        )
        right_point = np.asarray(
            right_keypoints[right_index].pt,
            dtype=np.float32,
        )
        disparity = float(left_point[0] - right_point[0])
        if disparity <= 1.0:
            continue
        depth = float(fx) * float(baseline) / disparity
        if depth < 0.5 or depth > 12.0:
            continue
        used_left.add(left_index)
        used_right.add(right_index)
        filtered.append(
            (
                distance,
                left_point,
                right_point,
                depth,
            )
        )
    if len(filtered) >= 3:
        dy = np.asarray(
            [
                item[2][1] - item[1][1]
                for item in filtered
            ],
            dtype=np.float32,
        )
        median_dy = float(np.median(dy))
        filtered = [
            item
            for item in filtered
            if abs(
                float(item[2][1] - item[1][1])
                - median_dy
            )
            <= 2.5
        ]
    filtered = filtered[:max_anchors]
    count = len(filtered)
    points_left = np.zeros((max_anchors, 2), dtype=np.float32)
    points_right = np.zeros((max_anchors, 2), dtype=np.float32)
    depths = np.zeros((max_anchors,), dtype=np.float32)
    weights = np.zeros((max_anchors,), dtype=np.float32)
    for index, (_, left_point, right_point, depth) in enumerate(
        filtered
    ):
        points_left[index] = left_point
        points_right[index] = right_point
        depths[index] = depth
        weights[index] = 1.0
    return (
        torch.from_numpy(points_left),
        torch.from_numpy(points_right),
        torch.from_numpy(depths),
        torch.from_numpy(weights),
    )


def soft_cap(value: torch.Tensor, scale: float) -> torch.Tensor:
    return value / (1.0 + value / max(scale, 1e-6))


def weighted_mean(
    value: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def self_supervised_loss(
    model: SeparateStereoCostVolumeNet,
    left: torch.Tensor,
    right: torch.Tensor,
    left_k: torch.Tensor,
    right_k: torch.Tensor,
    transform: torch.Tensor,
    inverse_transform: torch.Tensor,
    anchor_weight: float = 0.0,
    anchor_ce_ratio: float = 1.0,
    anchor_log_depth_ratio: float = 0.5,
    anchor_points_left: torch.Tensor | None = None,
    anchor_points_right: torch.Tensor | None = None,
    anchor_depth: torch.Tensor | None = None,
    anchor_weights: torch.Tensor | None = None,
    width: int = 0,
    height: int = 0,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch_size = left.shape[0]
    zero_distortion = torch.zeros(
        (batch_size, 4),
        device=left.device,
        dtype=left.dtype,
    )
    output_lr, output_rl, _ = model.forward_bidirectional_features(
        left,
        right,
        left_k.expand(batch_size, -1, -1),
        right_k.expand(batch_size, -1, -1),
        transform.expand(batch_size, -1, -1),
        inverse_transform.expand(batch_size, -1, -1),
    )
    warped_right, valid_rgb_lr = warp_cross_camera(
        output_lr["source_small"],
        output_lr["depth"],
        output_lr["target_k_feature"],
        output_lr["source_k_feature"],
        transform.expand(batch_size, -1, -1),
        "radtan",
        zero_distortion,
        zero_distortion,
    )
    warped_left, valid_rgb_rl = warp_cross_camera(
        output_rl["source_small"],
        output_rl["depth"],
        output_rl["target_k_feature"],
        output_rl["source_k_feature"],
        inverse_transform.expand(batch_size, -1, -1),
        "radtan",
        zero_distortion,
        zero_distortion,
    )
    right_in_left, valid_cycle_lr = warp_cross_camera(
        output_rl["depth"],
        output_lr["depth"],
        output_lr["target_k_feature"],
        output_lr["source_k_feature"],
        transform.expand(batch_size, -1, -1),
        "radtan",
        zero_distortion,
        zero_distortion,
    )
    left_in_right, valid_cycle_rl = warp_cross_camera(
        output_lr["depth"],
        output_rl["depth"],
        output_rl["target_k_feature"],
        output_rl["source_k_feature"],
        inverse_transform.expand(batch_size, -1, -1),
        "radtan",
        zero_distortion,
        zero_distortion,
    )
    cycle_error_lr = torch.abs(
        torch.log(output_lr["depth"].clamp_min(1e-5))
        - torch.log(right_in_left.clamp_min(1e-5))
    )
    cycle_error_rl = torch.abs(
        torch.log(output_rl["depth"].clamp_min(1e-5))
        - torch.log(left_in_right.clamp_min(1e-5))
    )
    visibility_lr = 0.20 + 0.80 * torch.exp(
        -cycle_error_lr / 0.25
    )
    visibility_rl = 0.20 + 0.80 * torch.exp(
        -cycle_error_rl / 0.25
    )
    weight_lr = (
        valid_rgb_lr * valid_cycle_lr * visibility_lr
    ).detach()
    weight_rl = (
        valid_rgb_rl * valid_cycle_rl * visibility_rl
    ).detach()
    photo_lr = soft_cap(
        photometric_error(
            output_lr["target_small"],
            warped_right,
        ),
        0.20,
    )
    photo_rl = soft_cap(
        photometric_error(
            output_rl["target_small"],
            warped_left,
        ),
        0.20,
    )
    census_lr = soft_cap(
        census_error(
            output_lr["target_small"],
            warped_right,
        ),
        0.25,
    )
    census_rl = soft_cap(
        census_error(
            output_rl["target_small"],
            warped_left,
        ),
        0.25,
    )
    dense_photo = 0.5 * (
        weighted_mean(photo_lr, weight_lr)
        + weighted_mean(photo_rl, weight_rl)
    )
    dense_census = 0.5 * (
        weighted_mean(census_lr, weight_lr)
        + weighted_mean(census_rl, weight_rl)
    )
    cycle_lr = F.smooth_l1_loss(
        torch.log(output_lr["depth"].clamp_min(1e-5)),
        torch.log(right_in_left.detach().clamp_min(1e-5)),
        beta=0.10,
        reduction="none",
    )
    cycle_rl = F.smooth_l1_loss(
        torch.log(output_rl["depth"].clamp_min(1e-5)),
        torch.log(left_in_right.detach().clamp_min(1e-5)),
        beta=0.10,
        reduction="none",
    )
    cycle = 0.5 * (
        weighted_mean(cycle_lr, weight_lr)
        + weighted_mean(cycle_rl, weight_rl)
    )
    smooth = 0.5 * (
        smoothness_loss(
            output_lr["depth"],
            output_lr["target_small"],
        )
        + smoothness_loss(
            output_rl["depth"],
            output_rl["target_small"],
        )
    )
    anchor_lr = output_lr["depth"].new_zeros(())
    anchor_rl = output_rl["depth"].new_zeros(())
    if (
        anchor_weight > 0.0
        and anchor_points_left is not None
        and anchor_points_right is not None
        and anchor_depth is not None
        and anchor_weights is not None
    ):
        anchor_lr = anchor_loss(
            output_lr,
            anchor_points_left,
            anchor_depth,
            anchor_weights,
            model.inverse_depth_bins,
            width,
            height,
            anchor_ce_ratio,
            anchor_log_depth_ratio,
        )
        anchor_rl = anchor_loss(
            output_rl,
            anchor_points_right,
            anchor_depth,
            anchor_weights,
            model.inverse_depth_bins,
            width,
            height,
            anchor_ce_ratio,
            anchor_log_depth_ratio,
        )
    loss = (
        0.10 * dense_photo
        + 0.05 * dense_census
        + 0.05 * cycle
        + 0.005 * smooth
        + anchor_weight * anchor_lr
        + anchor_weight * anchor_rl
    )
    stats = {
        "loss": float(loss.detach()),
        "photo": float(dense_photo.detach()),
        "census": float(dense_census.detach()),
        "cycle": float(cycle.detach()),
        "smooth": float(smooth.detach()),
        "anchor_lr": float(anchor_lr.detach()),
        "anchor_rl": float(anchor_rl.detach()),
        "anchor_points": (
            float((anchor_weights > 0).sum().detach())
            if anchor_weights is not None
            else 0.0
        ),
        "weight_lr": float(weight_lr.mean().detach()),
        "weight_rl": float(weight_rl.mean().detach()),
    }
    return loss, stats


def evaluate_heldout_scene(
    model: SeparateStereoCostVolumeNet,
    scene_dir: Path,
    frames: list[tuple[Path, Path, Path, Path]],
    height: int,
    device: torch.device,
    max_frames: int,
) -> dict:
    if max_frames > 0:
        frames = frames[:max_frames]
    width, source_width, source_height = scene_size(frames, height)
    calibration = parse_calibration(scene_dir / "calib.txt")
    left_k_np = scaled_camera_matrix(
        calibration["P0"][:, :3],
        source_width,
        source_height,
        width,
        height,
    )
    right_k_np = scaled_camera_matrix(
        calibration["P1"][:, :3],
        source_width,
        source_height,
        width,
        height,
    )
    transform_np = np.eye(4, dtype=np.float32)
    transform_np[0, 3] = -float(calibration["baseline"])
    dataset = SquidDataset(frames, width, height)
    items = [dataset[index] for index in range(len(dataset))]
    loader = DataLoader(
        CachedDataset(items),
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
    eval_args = argparse.Namespace(
        width=width,
        height=height,
    )
    clean = evaluate_clean_matcher(
        model,
        loader,
        eval_args,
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
    return {
        "frames": len(frames),
        "width": width,
        "height": height,
        "clean": clean,
        "standard": standard,
    }


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SeparateStereoCostVolumeNet, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )
    config = checkpoint.get("config", {})
    model = SeparateStereoCostVolumeNet(
        num_depth_bins=int(config.get("num_depth_bins", 64)),
        min_depth=float(config.get("min_depth", 0.5)),
        max_depth=float(config.get("max_depth", 12.0)),
        shared_encoder=bool(config.get("shared_encoder", False)),
        input_mode=str(config.get("input_mode", "rgb")),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def macro_clean(rows: list[dict]) -> dict[str, float]:
    keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float))
            and value is not None
            and np.isfinite(float(value))
        }
    )
    return {
        key: float(
            np.mean(
                [
                    float(row[key])
                    for row in rows
                    if row.get(key) is not None
                    and np.isfinite(float(row[key]))
                ]
            )
        )
        for key in keys
    }


def main() -> int:
    args = parse_args()
    model_specs = parse_checkpoint_specs(args.checkpoint)
    fold_indices = parse_int_list(args.folds)
    eval_steps = parse_int_list(args.eval_steps)
    if any(step > args.max_steps for step in eval_steps):
        raise ValueError("eval step exceeds max steps")
    if args.max_steps not in eval_steps:
        eval_steps.append(args.max_steps)
        eval_steps.sort()
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    scene_dirs = sorted(
        path for path in args.squid_root.glob("*") if path.is_dir()
    )
    if len(scene_dirs) != 4:
        raise ValueError(
            f"expected 4 SQUID scenes, found {len(scene_dirs)}"
        )
    scene_frames = {}
    for scene_dir in scene_dirs:
        frames = find_frames(scene_dir)
        if not frames:
            raise ValueError(f"no valid frames in {scene_dir}")
        scene_frames[scene_dir.name] = frames
    records = []
    for fold in fold_indices:
        if fold < 0 or fold >= len(scene_dirs):
            raise ValueError(f"invalid fold {fold}")
        heldout_dir = scene_dirs[fold]
        train_scenes = [
            scene_dir
            for index, scene_dir in enumerate(scene_dirs)
            if index != fold
        ]
        adapt_scenes = {
            scene_dir.name: build_adapt_scene(
                scene_dir,
                scene_frames[scene_dir.name],
                args.height,
                args.anchor_mode,
                args.max_anchors,
            )
            for scene_dir in train_scenes
        }
        train_scene_names = sorted(adapt_scenes)
        for model_name, checkpoint_path in model_specs:
            run_start = time.time()
            model, checkpoint = load_model(checkpoint_path, device)
            if args.trainable == "cost_net":
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                for parameter in model.cost_net.parameters():
                    parameter.requires_grad_(True)
            trainable_parameters = [
                parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            ]
            optimizer = torch.optim.AdamW(
                trainable_parameters,
                lr=args.lr,
                weight_decay=args.weight_decay,
            )
            run_dir = args.out / f"fold{fold}" / model_name
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "train_log.jsonl"
            log_path.write_text("", encoding="utf-8")
            rng = random.Random(args.seed + fold * 1000)
            torch.manual_seed(args.seed + fold)

            def evaluate(step: int) -> None:
                model.eval()
                metrics = evaluate_heldout_scene(
                    model,
                    heldout_dir,
                    scene_frames[heldout_dir.name],
                    args.height,
                    device,
                    args.eval_max_frames,
                )
                record = {
                    "model": model_name,
                    "fold": fold,
                    "heldout_scene": heldout_dir.name,
                    "step": step,
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_original_step": checkpoint.get("step"),
                    "train_scenes": train_scene_names,
                    "elapsed_s": time.time() - run_start,
                    **metrics,
                }
                path = run_dir / f"step_{step:04d}.json"
                path.write_text(
                    json.dumps(record, indent=2),
                    encoding="utf-8",
                )
                records.append(record)
                print(
                    f"EVAL fold={fold} model={model_name} "
                    f"step={step} scene={heldout_dir.name} "
                    f"abs_rel="
                    f"{metrics['clean']['scaled_abs_rel']:.6f}",
                    flush=True,
                )

            if 0 in eval_steps:
                evaluate(0)
            model.train()
            for step in range(1, args.max_steps + 1):
                scene_name = rng.choice(train_scene_names)
                scene = adapt_scenes[scene_name]
                indices = rng.sample(
                    range(len(scene.images)),
                    k=min(args.batch_size, len(scene.images)),
                )
                left = torch.stack(
                    [scene.images[index][0] for index in indices]
                ).to(device)
                right = torch.stack(
                    [scene.images[index][1] for index in indices]
                ).to(device)
                left_k = scene.left_k.to(device)
                right_k = scene.right_k.to(device)
                transform = scene.transform.to(device)
                inverse_transform = scene.inverse_transform.to(device)
                anchor_points_left = torch.stack(
                    [scene.anchors[index][0] for index in indices]
                ).to(device)
                anchor_points_right = torch.stack(
                    [scene.anchors[index][1] for index in indices]
                ).to(device)
                anchor_depth = torch.stack(
                    [scene.anchors[index][2] for index in indices]
                ).to(device)
                anchor_weights = torch.stack(
                    [scene.anchors[index][3] for index in indices]
                ).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, stats = self_supervised_loss(
                    model,
                    left,
                    right,
                    left_k,
                    right_k,
                    transform,
                    inverse_transform,
                    anchor_weight=(
                        args.anchor_weight
                        if args.anchor_mode == "sift"
                        else 0.0
                    ),
                    anchor_ce_ratio=args.anchor_ce_ratio,
                    anchor_log_depth_ratio=(
                        args.anchor_log_depth_ratio
                    ),
                    anchor_points_left=anchor_points_left,
                    anchor_points_right=anchor_points_right,
                    anchor_depth=anchor_depth,
                    anchor_weights=anchor_weights,
                    width=scene.width,
                    height=args.height,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    5.0,
                )
                optimizer.step()
                log_row = {
                    "step": step,
                    "scene": scene_name,
                    "indices": indices,
                    **stats,
                    "elapsed_s": time.time() - run_start,
                }
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(log_row) + "\n")
                if step in eval_steps:
                    evaluate(step)
                    model.train()
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": checkpoint.get("config", {}),
                    "step": args.max_steps,
                    "source_checkpoint": str(checkpoint_path),
                    "fold": fold,
                    "heldout_scene": heldout_dir.name,
                    "adaptation_config": {
                        "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "batch_size": args.batch_size,
                        "seed": args.seed,
                        "max_steps": args.max_steps,
                        "height": args.height,
                        "trainable": args.trainable,
                        "anchor_mode": args.anchor_mode,
                        "anchor_weight": args.anchor_weight,
                        "max_anchors": args.max_anchors,
                    },
                },
                run_dir / "adapted.pt",
            )
            del optimizer, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summary = {
        "protocol": {
            "adaptation": "self_supervised_stereo_no_gt",
            "heldout": "leave_one_scene_out",
            "seed": args.seed,
            "max_steps": args.max_steps,
            "eval_steps": eval_steps,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "height": args.height,
            "trainable": args.trainable,
            "anchor_mode": args.anchor_mode,
            "anchor_weight": args.anchor_weight,
            "max_anchors": args.max_anchors,
            "loss_weights": {
                "photo": 0.10,
                "census": 0.05,
                "cycle": 0.05,
                "smooth": 0.005,
            },
        },
        "models": {},
    }
    for model_name, _ in model_specs:
        model_summary = {}
        for step in eval_steps:
            rows = [
                record
                for record in records
                if record["model"] == model_name
                and record["step"] == step
            ]
            if not rows:
                continue
            model_summary[str(step)] = {
                "scenes": {
                    row["heldout_scene"]: {
                        "clean": row["clean"],
                        "standard": row["standard"],
                    }
                    for row in rows
                },
                "macro": {
                    "clean": macro_clean(
                        [row["clean"] for row in rows]
                    ),
                    "standard": {
                        group: mean_dicts(
                            [
                                row["standard"][group]
                                for row in rows
                            ]
                        )
                        for group in ("all", "gt_le_12")
                    },
                },
            }
        summary["models"][model_name] = model_summary
    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"SUMMARY {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
