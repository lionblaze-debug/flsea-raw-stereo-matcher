from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.p1_data import (
    build_undistort_maps,
    load_depth,
    load_rgb,
)
from arc_depth.stereo_matcher import StereoCostVolumeNet
from audit_epipolar_line_matcher import (
    mutual_sift_matches,
    right_path,
)


@dataclass
class PreparedFrame:
    image_key: str
    left: np.ndarray
    right: np.ndarray
    points_left: np.ndarray
    points_right: np.ndarray
    depth: np.ndarray
    weights: np.ndarray
    boundary_flags: np.ndarray | None = None
    gt_depth: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a from-scratch cross-camera stereo cost volume "
            "using geometrically verified sparse SIFT labels"
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/home/liuziang/project/datasets/FLSea"),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("/project/liuziang/ARC-Depth"),
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--train-frames", type=int, default=256)
    parser.add_argument("--val-frames", type=int, default=32)
    parser.add_argument(
        "--val-manifest-name",
        default="val_eval.jsonl",
    )
    parser.add_argument("--max-points", type=int, default=96)
    parser.add_argument("--min-points", type=int, default=12)
    parser.add_argument("--max-sift-features", type=int, default=4000)
    parser.add_argument("--reprojection-px", type=float, default=1.5)
    parser.add_argument("--num-depth-bins", type=int, default=64)
    parser.add_argument("--min-depth", type=float, default=0.5)
    parser.add_argument("--max-depth", type=float, default=12.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def unique_target_records(records: list[dict]) -> list[dict]:
    seen = set()
    output = []
    for record in records:
        key = str(record.get("target_image", record.get("image", "")))
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(record)
    return output


def load_undistorted_u8(
    path: Path,
    maps: tuple[np.ndarray, np.ndarray],
    height: int,
    width: int,
) -> np.ndarray:
    image = (
        load_rgb(path, height, width)
        .permute(1, 2, 0)
        .numpy()
    )
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return cv2.remap(
        image,
        maps[0],
        maps[1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def boundary_mask(
    gt: np.ndarray,
    dilation: int = 7,
) -> np.ndarray:
    valid = np.isfinite(gt) & (gt > 0)
    log_depth = np.log(np.maximum(gt, 1e-6)).astype(
        np.float32
    )
    gx = cv2.Sobel(log_depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_depth, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)
    if not valid.any():
        return np.zeros_like(valid)
    mask = (
        gradient
        >= float(np.quantile(gradient[valid], 0.90))
    ) & valid
    return cv2.dilate(
        mask.astype(np.uint8),
        np.ones((dilation, dilation), dtype=np.uint8),
    ).astype(bool)


def direct_triangulation(
    points_left: np.ndarray,
    points_right: np.ndarray,
    left_k: np.ndarray,
    right_k: np.ndarray,
    right_to_left: np.ndarray,
    reprojection_px: float,
    min_depth: float,
    max_depth: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    transform = np.asarray(
        right_to_left,
        dtype=np.float64,
    )
    rotation = transform[:3, :3]
    translation = transform[:3, 3] / 1000.0
    p_left = left_k @ np.c_[np.eye(3), np.zeros(3)]
    p_right = right_k @ np.c_[rotation, translation]
    homogeneous = cv2.triangulatePoints(
        p_left,
        p_right,
        points_left.T,
        points_right.T,
    )
    points = (homogeneous[:3] / homogeneous[3:4]).T
    right_points = points @ rotation.T + translation
    projected_left = points @ left_k.T
    projected_right = right_points @ right_k.T
    projected_left = (
        projected_left[:, :2] / projected_left[:, 2:3]
    )
    projected_right = (
        projected_right[:, :2] / projected_right[:, 2:3]
    )
    error = 0.5 * (
        np.linalg.norm(
            projected_left - points_left,
            axis=1,
        )
        + np.linalg.norm(
            projected_right - points_right,
            axis=1,
        )
    )
    depth = points[:, 2]
    valid = (
        np.isfinite(depth)
        & (depth >= min_depth)
        & (depth <= max_depth)
        & (right_points[:, 2] > 0)
        & (error <= reprojection_px)
    )
    return depth, error, right_points, valid


def prepare_frames(
    records: list[dict],
    args: argparse.Namespace,
    calibration,
    left_maps: tuple[np.ndarray, np.ndarray],
    right_maps: tuple[np.ndarray, np.ndarray],
    left_k: np.ndarray,
    right_k: np.ndarray,
    include_gt_boundary: bool,
) -> list[PreparedFrame]:
    frames = []
    for record in records:
        image_key = str(record.get("image", record.get("target_image")))
        left = load_undistorted_u8(
            args.root / image_key,
            left_maps,
            args.height,
            args.width,
        )
        right = load_undistorted_u8(
            right_path(args.root, image_key),
            right_maps,
            args.height,
            args.width,
        )
        left_gray = cv2.cvtColor(
            left,
            cv2.COLOR_RGB2GRAY,
        )
        right_gray = cv2.cvtColor(
            right,
            cv2.COLOR_RGB2GRAY,
        )
        points_left, points_right, _ = mutual_sift_matches(
            left_gray,
            right_gray,
            args.max_sift_features,
        )
        if len(points_left) < args.min_points:
            continue
        depth, error, _, valid = direct_triangulation(
            points_left,
            points_right,
            left_k,
            right_k,
            calibration.stereo_t_c1_c2,
            args.reprojection_px,
            args.min_depth,
            args.max_depth,
        )
        points_left = points_left[valid]
        points_right = points_right[valid]
        depth = depth[valid]
        error = error[valid]
        if len(points_left) < args.min_points:
            continue
        if len(points_left) > args.max_points:
            indices = np.linspace(
                0,
                len(points_left) - 1,
                args.max_points,
            ).astype(np.int64)
            points_left = points_left[indices]
            points_right = points_right[indices]
            depth = depth[indices]
            error = error[indices]
        weights = np.exp(
            -error / max(args.reprojection_px, 1e-6)
        ).astype(np.float32)
        boundary_flags = None
        gt_depth = None
        if include_gt_boundary:
            gt_path = (
                args.root / record["depth"]
                if "depth" in record
                else args.root / record["target_depth"]
            )
            gt = load_depth(
                gt_path,
                args.height,
                args.width,
            )[0].numpy()
            gt = cv2.remap(
                gt,
                left_maps[0],
                left_maps[1],
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            gt_depth = gt.astype(np.float32)
            mask = boundary_mask(gt)
            x = np.clip(
                np.round(points_left[:, 0]).astype(int),
                0,
                args.width - 1,
            )
            y = np.clip(
                np.round(points_left[:, 1]).astype(int),
                0,
                args.height - 1,
            )
            boundary_flags = mask[y, x]
        frames.append(
            PreparedFrame(
                image_key=image_key,
                left=left,
                right=right,
                points_left=points_left.astype(np.float32),
                points_right=points_right.astype(np.float32),
                depth=depth.astype(np.float32),
                weights=weights,
                boundary_flags=boundary_flags,
                gt_depth=gt_depth,
            )
        )
    return frames


class PreparedStereoDataset(Dataset):
    def __init__(
        self,
        frames: list[PreparedFrame],
        max_points: int,
    ) -> None:
        self.frames = frames
        self.max_points = int(max_points)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        frame = self.frames[index]
        count = len(frame.points_left)
        points_left = torch.zeros(
            (self.max_points, 2),
            dtype=torch.float32,
        )
        points_right = torch.zeros_like(points_left)
        depth = torch.zeros(
            (self.max_points,),
            dtype=torch.float32,
        )
        weights = torch.zeros_like(depth)
        boundary = torch.zeros(
            (self.max_points,),
            dtype=torch.bool,
        )
        points_left[:count] = torch.from_numpy(
            frame.points_left
        )
        points_right[:count] = torch.from_numpy(
            frame.points_right
        )
        depth[:count] = torch.from_numpy(frame.depth)
        weights[:count] = torch.from_numpy(frame.weights)
        if frame.boundary_flags is not None:
            boundary[:count] = torch.from_numpy(
                frame.boundary_flags
            )
        output = {
            "left": torch.from_numpy(
                frame.left
            ).permute(2, 0, 1).float() / 255.0,
            "right": torch.from_numpy(
                frame.right
            ).permute(2, 0, 1).float() / 255.0,
            "points_left": points_left,
            "points_right": points_right,
            "depth": depth,
            "weight": weights,
            "boundary": boundary,
            "count": count,
            "image_key": frame.image_key,
        }
        if frame.gt_depth is not None:
            output["gt_depth"] = torch.from_numpy(
                frame.gt_depth
            )[None]
        return output


def collate_frames(batch: list[dict]) -> dict:
    output = {}
    for key in batch[0]:
        if key == "image_key":
            output[key] = [item[key] for item in batch]
        elif key == "count":
            output[key] = torch.tensor(
                [int(item[key]) for item in batch],
                dtype=torch.long,
            )
        else:
            output[key] = torch.stack(
                [item[key] for item in batch]
            )
    return output


def sample_map(
    tensor: torch.Tensor,
    points: torch.Tensor,
    image_width: int,
    image_height: int,
) -> torch.Tensor:
    _, _, height, width = tensor.shape
    x = (
        (points[..., 0] + 0.5)
        * width
        / max(image_width, 1)
        - 0.5
    )
    y = (
        (points[..., 1] + 0.5)
        * height
        / max(image_height, 1)
        - 0.5
    )
    grid_x = 2.0 * x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * y / max(height - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)[:, None]
    sampled = F.grid_sample(
        tensor,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.squeeze(2).transpose(1, 2)


def project_to_right(
    points_left: torch.Tensor,
    depth: torch.Tensor,
    left_k: torch.Tensor,
    right_k: torch.Tensor,
    transform: torch.Tensor,
) -> torch.Tensor:
    batch, count, _ = points_left.shape
    left_k = left_k.expand(batch, -1, -1)
    right_k = right_k.expand(batch, -1, -1)
    transform = transform.expand(batch, -1, -1)
    homogeneous = torch.cat(
        [
            points_left,
            torch.ones(
                (batch, count, 1),
                device=points_left.device,
                dtype=points_left.dtype,
            ),
        ],
        dim=-1,
    )
    rays = torch.bmm(
        homogeneous,
        torch.inverse(left_k).transpose(1, 2),
    )
    rays = rays / rays[:, :, 2:3].clamp_min(1e-8)
    camera = rays * depth.unsqueeze(-1)
    camera_h = torch.cat(
        [
            camera,
            torch.ones(
                (batch, count, 1),
                device=points_left.device,
                dtype=points_left.dtype,
            ),
        ],
        dim=-1,
    )
    source_camera = torch.bmm(
        camera_h,
        transform.transpose(1, 2),
    )[:, :, :3]
    projected = torch.bmm(
        source_camera,
        right_k.transpose(1, 2),
    )
    return projected[:, :, :2] / projected[:, :, 2:3].clamp_min(
        1e-8
    )


def evaluate(
    model: StereoCostVolumeNet,
    loader: DataLoader,
    args: argparse.Namespace,
    left_k: torch.Tensor,
    right_k: torch.Tensor,
    transform: torch.Tensor,
    device: torch.device,
) -> dict:
    model.eval()
    all_error = []
    all_depth_error = []
    boundary_error = []
    boundary_count = 0
    point_count = 0
    with torch.no_grad():
        for batch in loader:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            points_left = batch["points_left"].to(device)
            points_right = batch["points_right"].to(device)
            depth_gt = batch["depth"].to(device)
            mask = batch["weight"].to(device) > 0
            boundary = batch["boundary"].to(device) & mask
            output = model(
                left,
                right,
                left_k.expand(left.shape[0], -1, -1),
                right_k.expand(left.shape[0], -1, -1),
                transform.expand(left.shape[0], -1, -1),
            )
            depth_pred = sample_map(
                output["depth"],
                points_left,
                args.width,
                args.height,
            ).squeeze(-1)
            projected = project_to_right(
                points_left,
                depth_pred,
                left_k,
                right_k,
                transform,
            )
            error = torch.linalg.norm(
                projected - points_right,
                dim=-1,
            )
            depth_error = torch.abs(
                torch.log(
                    depth_pred.clamp_min(1e-5)
                )
                - torch.log(
                    depth_gt.clamp_min(1e-5)
                )
            )
            all_error.extend(
                error[mask].cpu().numpy().tolist()
            )
            all_depth_error.extend(
                depth_error[mask].cpu().numpy().tolist()
            )
            if boundary.any():
                boundary_error.extend(
                    error[boundary].cpu().numpy().tolist()
                )
                boundary_count += int(boundary.sum())
            point_count += int(mask.sum())
    errors = np.asarray(all_error, dtype=np.float64)
    depth_errors = np.asarray(
        all_depth_error,
        dtype=np.float64,
    )
    boundary_errors = np.asarray(
        boundary_error,
        dtype=np.float64,
    )
    result = {
        "points": point_count,
        "endpoint_error_median_px": float(
            np.median(errors)
        )
        if len(errors)
        else None,
        "hit_at_2px": float(
            np.mean(errors <= 2.0)
        )
        if len(errors)
        else None,
        "hit_at_5px": float(
            np.mean(errors <= 5.0)
        )
        if len(errors)
        else None,
        "depth_log_mae": float(
            np.mean(depth_errors)
        )
        if len(depth_errors)
        else None,
        "boundary_points": boundary_count,
        "boundary_error_median_px": float(
            np.median(boundary_errors)
        )
        if len(boundary_errors)
        else None,
        "boundary_hit_at_5px": float(
            np.mean(boundary_errors <= 5.0)
        )
        if len(boundary_errors)
        else None,
    }
    model.train()
    return result


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    left_k_np = calibration.left_k.copy()
    right_k_np = calibration.right_k.copy()
    left_k_np[0, :] *= args.width / calibration.width
    left_k_np[1, :] *= args.height / calibration.height
    right_k_np[0, :] *= args.width / calibration.width
    right_k_np[1, :] *= args.height / calibration.height
    left_maps = build_undistort_maps(
        calibration.left_k,
        calibration.left_dist,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    )
    right_maps = build_undistort_maps(
        calibration.right_k,
        calibration.right_dist,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    )
    transform_np = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float32,
    ).copy()
    transform_np[:3, 3] /= 1000.0
    fold_root = (
        args.project_root
        / "manifests_protocols/folds"
        / f"fold{args.fold}"
    )
    train_records = unique_target_records(
        read_jsonl(fold_root / "train_triplets.jsonl")
    )
    train_records = evenly_spaced_rows(
        train_records,
        args.train_frames,
    )
    val_records = evenly_spaced_rows(
        read_jsonl(
            fold_root / args.val_manifest_name
        ),
        args.val_frames,
    )
    start = time.time()
    train_frames = prepare_frames(
        train_records,
        args,
        calibration,
        left_maps,
        right_maps,
        left_k_np,
        right_k_np,
        include_gt_boundary=False,
    )
    val_frames = prepare_frames(
        val_records,
        args,
        calibration,
        left_maps,
        right_maps,
        left_k_np,
        right_k_np,
        include_gt_boundary=True,
    )
    if len(train_frames) < 2 or len(val_frames) < 1:
        raise RuntimeError(
            f"insufficient frames: train={len(train_frames)} val={len(val_frames)}"
        )
    train_dataset = PreparedStereoDataset(
        train_frames,
        args.max_points,
    )
    val_dataset = PreparedStereoDataset(
        val_frames,
        args.max_points,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        collate_fn=collate_frames,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_frames,
    )
    model = StereoCostVolumeNet(
        num_depth_bins=args.num_depth_bins,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    left_k = torch.from_numpy(
        left_k_np[None]
    ).float().to(device)
    right_k = torch.from_numpy(
        right_k_np[None]
    ).float().to(device)
    transform = torch.from_numpy(
        transform_np[None]
    ).float().to(device)
    metrics_path = args.out / "train_metrics.jsonl"
    step = 0
    best_error = float("inf")
    print(
        json.dumps(
            {
                "event": "start",
                "fold": args.fold,
                "train_frames": len(train_frames),
                "val_frames": len(val_frames),
                "pretrained": False,
                "prepare_seconds": time.time() - start,
            }
        ),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            step += 1
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            points_left = batch["points_left"].to(device)
            depth_gt = batch["depth"].to(device)
            weight = batch["weight"].to(device)
            mask = weight > 0
            batch_size = left.shape[0]
            output = model(
                left,
                right,
                left_k.repeat(batch_size, 1, 1),
                right_k.repeat(batch_size, 1, 1),
                transform.repeat(batch_size, 1, 1),
            )
            sampled_logits = sample_map(
                output["logits"],
                points_left,
                args.width,
                args.height,
            )
            sampled_depth = sample_map(
                output["depth"],
                points_left,
                args.width,
                args.height,
            ).squeeze(-1)
            inverse_target = 1.0 / depth_gt.clamp_min(1e-5)
            target_bin = torch.argmin(
                torch.abs(
                    inverse_target.unsqueeze(-1)
                    - model.inverse_depth_bins.reshape(1, 1, -1)
                ),
                dim=-1,
            )
            ce = F.cross_entropy(
                sampled_logits.reshape(-1, args.num_depth_bins),
                target_bin.reshape(-1),
                reduction="none",
            ).reshape_as(depth_gt)
            log_depth = F.smooth_l1_loss(
                torch.log(sampled_depth.clamp_min(1e-5)),
                torch.log(depth_gt.clamp_min(1e-5)),
                beta=0.05,
                reduction="none",
            )
            per_point = ce + 0.5 * log_depth
            loss = (
                per_point * weight * mask
            ).sum() / (weight * mask).sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            optimizer.step()
            if step % 50 == 0:
                record = {
                    "event": "step",
                    "epoch": epoch,
                    "step": step,
                    "loss": float(loss.detach()),
                    "ce": float(
                        (ce * weight * mask).sum()
                        / (weight * mask).sum().clamp_min(1.0)
                    ),
                    "log_depth": float(
                        (log_depth * weight * mask).sum()
                        / (weight * mask).sum().clamp_min(1.0)
                    ),
                    "elapsed_s": time.time() - start,
                }
                print(json.dumps(record), flush=True)
                with metrics_path.open(
                    "a",
                    encoding="utf-8",
                ) as handle:
                    handle.write(json.dumps(record) + "\n")
            if (
                step % args.eval_every == 0
                or step >= args.max_steps
            ):
                metrics = evaluate(
                    model,
                    val_loader,
                    args,
                    left_k,
                    right_k,
                    transform,
                    device,
                )
                record = {
                    "event": "val",
                    "step": step,
                    **metrics,
                }
                print(json.dumps(record), flush=True)
                with metrics_path.open(
                    "a",
                    encoding="utf-8",
                ) as handle:
                    handle.write(json.dumps(record) + "\n")
                median_error = metrics[
                    "endpoint_error_median_px"
                ]
                if (
                    median_error is not None
                    and median_error < best_error
                ):
                    best_error = median_error
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": vars(args),
                            "step": step,
                            "metrics": metrics,
                        },
                        args.out / "best.pt",
                    )
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": vars(args),
                        "step": step,
                        "metrics": metrics,
                    },
                    args.out / "latest.pt",
                )
            if step >= args.max_steps:
                break
        if step >= args.max_steps:
            break
    print(
        json.dumps(
            {
                "event": "done",
                "steps": step,
                "best_error": best_error,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
