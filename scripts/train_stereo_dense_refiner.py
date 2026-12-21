from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.camera_model import warp_cross_camera
from arc_depth.independent_geometry import (
    auroc,
    evenly_spaced_rows,
)
from arc_depth.mono import (
    photometric_error,
    smoothness_loss,
)
from arc_depth.p1_data import (
    build_undistort_maps,
)
from arc_depth.stereo_matcher import StereoCostVolumeRefiner
from diagnose_depth_geometry import analyze_frame
from train_stereo_costvolume_matcher import (
    PreparedStereoDataset,
    collate_frames,
    prepare_frames,
    project_to_right,
    read_jsonl,
    sample_map,
    unique_target_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a high-resolution local stereo cost-volume refiner "
            "with dense feature/photometric consistency"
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
    parser.add_argument(
        "--base-run-root",
        type=Path,
        default=Path(
            "/project/liuziang/ARC-Depth/runs/"
            "STEREO_MATCHER_VAL"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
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
    parser.add_argument("--min-depth", type=float, default=0.5)
    parser.add_argument("--max-depth", type=float, default=12.0)
    parser.add_argument("--num-depth-bins", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--dense-feature-weight", type=float, default=0.25)
    parser.add_argument("--dense-photo-weight", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.005)
    parser.add_argument("--coarse-weight", type=float, default=0.02)
    parser.add_argument("--visibility-weight", type=float, default=0.05)
    parser.add_argument("--endpoint-weight", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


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
    mask = (
        gradient
        >= float(np.quantile(gradient[valid], 0.90))
    ) & valid
    return cv2.dilate(
        mask.astype(np.uint8),
        np.ones((dilation, dilation), dtype=np.uint8),
    ).astype(bool)


def absolute_relative_error(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float | None:
    selected = (
        mask
        & np.isfinite(prediction)
        & np.isfinite(target)
        & (prediction > 0)
        & (target > 0)
    )
    if int(selected.sum()) < 100:
        return None
    return float(
        np.mean(
            np.abs(prediction[selected] - target[selected])
            / target[selected]
        )
    )


def evaluate_refiner(
    model: StereoCostVolumeRefiner,
    loader: DataLoader,
    args: argparse.Namespace,
    left_k: torch.Tensor,
    right_k: torch.Tensor,
    transform: torch.Tensor,
    device: torch.device,
) -> dict:
    model.eval()
    endpoint_errors = []
    boundary_endpoint_errors = []
    dense_rows = []
    with torch.no_grad():
        for batch in loader:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            points_left = batch["points_left"].to(device)
            points_right = batch["points_right"].to(device)
            depth_gt_points = batch["depth"].to(device)
            weight = batch["weight"].to(device)
            mask = weight > 0
            boundary_flag = batch["boundary"].to(device) & mask
            batch_size = left.shape[0]
            output = model(
                left,
                right,
                left_k.expand(batch_size, -1, -1),
                right_k.expand(batch_size, -1, -1),
                transform.expand(batch_size, -1, -1),
            )
            depth_points = sample_map(
                output["depth"],
                points_left,
                args.width,
                args.height,
            ).squeeze(-1)
            projected = project_to_right(
                points_left,
                depth_points,
                left_k,
                right_k,
                transform,
            )
            error = torch.linalg.norm(
                projected - points_right,
                dim=-1,
            )
            endpoint_errors.extend(
                error[mask].cpu().numpy().tolist()
            )
            if boundary_flag.any():
                boundary_endpoint_errors.extend(
                    error[boundary_flag]
                    .cpu()
                    .numpy()
                    .tolist()
                )

            depth_full = F.interpolate(
                output["depth"],
                size=(args.height, args.width),
                mode="bilinear",
                align_corners=False,
            )
            entropy_full = F.interpolate(
                output["entropy"],
                size=(args.height, args.width),
                mode="bilinear",
                align_corners=False,
            )
            for index in range(batch_size):
                gt = batch["gt_depth"][index, 0].numpy()
                prediction = depth_full[
                    index, 0
                ].cpu().numpy()
                entropy = entropy_full[
                    index, 0
                ].cpu().numpy()
                valid = (
                    np.isfinite(gt)
                    & np.isfinite(prediction)
                    & (gt > 0)
                    & (prediction > 0)
                )
                if int(valid.sum()) < 100:
                    continue
                scale = float(
                    np.median(
                        gt[valid] / prediction[valid]
                    )
                )
                scaled = prediction * scale
                boundary = boundary_mask(gt)
                geometry = analyze_frame(
                    batch["left"][index].numpy(),
                    gt,
                    scaled,
                )
                if geometry is None:
                    continue
                log_pred = np.log(
                    np.maximum(scaled, 1e-6)
                ).astype(np.float32)
                gx = cv2.Sobel(
                    log_pred,
                    cv2.CV_32F,
                    1,
                    0,
                    ksize=3,
                )
                gy = cv2.Sobel(
                    log_pred,
                    cv2.CV_32F,
                    0,
                    1,
                    ksize=3,
                )
                gradient = np.sqrt(gx * gx + gy * gy)
                interior = valid.copy()
                interior[:, :-1] &= valid[:, 1:]
                interior[:, 1:] &= valid[:, :-1]
                interior[:-1, :] &= valid[1:, :]
                interior[1:, :] &= valid[:-1, :]
                boundary_interior = boundary & interior
                local_auc = (
                    auroc(
                        boundary_interior[interior],
                        gradient[interior],
                    )
                    if boundary_interior[interior].sum()
                    >= 20
                    and (~boundary_interior[interior]).sum()
                    >= 20
                    else None
                )
                dense_rows.append(
                    {
                        "scaled_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            valid,
                        ),
                        "boundary_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            boundary,
                        ),
                        "edge_recall": geometry["gradient"][
                            "edge_recall"
                        ],
                        "texture_leak": geometry["gradient"][
                            "texture_leak"
                        ],
                        "boundary_gradient_auroc": local_auc,
                        "boundary_entropy_below_0p5": float(
                            np.mean(
                                entropy[boundary] < 0.5
                            )
                        )
                        if boundary.any()
                        else None,
                    }
                )
    endpoints = np.asarray(
        endpoint_errors,
        dtype=np.float64,
    )
    boundary_endpoints = np.asarray(
        boundary_endpoint_errors,
        dtype=np.float64,
    )
    result = {
        "endpoint_points": int(len(endpoints)),
        "endpoint_error_median_px": (
            float(np.median(endpoints))
            if len(endpoints)
            else None
        ),
        "endpoint_hit_at_5px": (
            float(np.mean(endpoints <= 5.0))
            if len(endpoints)
            else None
        ),
        "boundary_endpoint_points": int(
            len(boundary_endpoints)
        ),
        "boundary_endpoint_error_median_px": (
            float(np.median(boundary_endpoints))
            if len(boundary_endpoints)
            else None
        ),
        "boundary_endpoint_hit_at_5px": (
            float(np.mean(boundary_endpoints <= 5.0))
            if len(boundary_endpoints)
            else None
        ),
        "dense_frames": len(dense_rows),
    }
    for key in (
        "scaled_abs_rel",
        "boundary_abs_rel",
        "edge_recall",
        "texture_leak",
        "boundary_gradient_auroc",
        "boundary_entropy_below_0p5",
    ):
        values = [
            float(row[key])
            for row in dense_rows
            if row.get(key) is not None
            and np.isfinite(float(row[key]))
        ]
        result[key] = float(np.mean(values)) if values else None
    if (
        result["boundary_abs_rel"] is not None
        and result["boundary_gradient_auroc"] is not None
    ):
        result["dense_score"] = float(
            result["boundary_abs_rel"]
            + 0.25
            * (1.0 - result["boundary_gradient_auroc"])
        )
    else:
        result["dense_score"] = None
    model.train()
    return result


def soft_cap(
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return value / (1.0 + value / max(scale, 1e-6))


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
    train_records = evenly_spaced_rows(
        unique_target_records(
            read_jsonl(fold_root / "train_triplets.jsonl")
        ),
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
            f"insufficient frames train={len(train_frames)} val={len(val_frames)}"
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
    base_checkpoint_path = (
        args.base_run_root
        / f"fold{args.fold}/best.pt"
    )
    base_checkpoint = torch.load(
        base_checkpoint_path,
        map_location=device,
    )
    base_config = dict(base_checkpoint["config"])
    model = StereoCostVolumeRefiner(
        base_config=base_config,
        num_offsets=17,
        half_width=8,
    ).to(device)
    model.base.load_state_dict(
        base_checkpoint["model"]
    )
    model.freeze_encoder()
    train_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        train_parameters,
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
    model_path = args.out / "best.pt"
    step = 0
    best_score = float("inf")
    print(
        json.dumps(
            {
                "event": "start",
                "fold": args.fold,
                "train_frames": len(train_frames),
                "val_frames": len(val_frames),
                "base_checkpoint": str(base_checkpoint_path),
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
            points_right = batch["points_right"].to(device)
            depth_gt = batch["depth"].to(device)
            point_weight = batch["weight"].to(device)
            point_mask = point_weight > 0
            batch_size = left.shape[0]
            output = model(
                left,
                right,
                left_k.expand(batch_size, -1, -1),
                right_k.expand(batch_size, -1, -1),
                transform.expand(batch_size, -1, -1),
            )
            depth_points = sample_map(
                output["depth"],
                points_left,
                args.width,
                args.height,
            ).squeeze(-1)
            log_loss = F.smooth_l1_loss(
                torch.log(depth_points.clamp_min(1e-5)),
                torch.log(depth_gt.clamp_min(1e-5)),
                beta=0.05,
                reduction="none",
            )
            projected = project_to_right(
                points_left,
                depth_points,
                left_k,
                right_k,
                transform,
            )
            endpoint_error = torch.sqrt(
                (
                    projected - points_right
                ).square().sum(dim=-1)
                + 1e-6
            )
            endpoint_loss = F.smooth_l1_loss(
                endpoint_error,
                torch.zeros_like(endpoint_error),
                beta=2.0,
                reduction="none",
            )
            denom = (point_weight * point_mask).sum().clamp_min(1.0)
            anchor_loss = (
                (log_loss * point_weight * point_mask).sum()
                / denom
            )
            endpoint_loss = (
                (
                    endpoint_loss
                    * point_weight
                    * point_mask
                ).sum()
                / denom
            )
            zero_distortion = torch.zeros(
                (batch_size, 4),
                device=device,
                dtype=left.dtype,
            )
            warped_stem, valid_stem = warp_cross_camera(
                output["source_stem"],
                output["depth"],
                output["target_k_half"],
                output["source_k_half"],
                transform.expand(batch_size, -1, -1),
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            cosine = (
                F.normalize(output["target_stem"], dim=1)
                * F.normalize(warped_stem, dim=1)
            ).sum(dim=1, keepdim=True)
            dense_feature = soft_cap(
                (1.0 - cosine).clamp(0.0, 2.0),
                0.5,
            )
            visibility = output["cost_visibility"].detach()
            dense_feature_weight = (
                valid_stem * (0.15 + 0.85 * visibility)
            )
            dense_feature_loss = (
                dense_feature * dense_feature_weight
            ).sum() / dense_feature_weight.sum().clamp_min(1.0)
            warped_rgb, valid_rgb = warp_cross_camera(
                output["source_small"],
                output["depth"],
                output["target_k_half"],
                output["source_k_half"],
                transform.expand(batch_size, -1, -1),
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            photo = photometric_error(
                output["target_small"],
                warped_rgb,
            )
            dense_photo = soft_cap(photo, 0.20)
            dense_photo_weight = (
                valid_rgb * (0.15 + 0.85 * visibility)
            )
            dense_photo_loss = (
                dense_photo * dense_photo_weight
            ).sum() / dense_photo_weight.sum().clamp_min(1.0)
            smooth = smoothness_loss(
                output["depth"],
                output["target_small"],
            )
            coarse_retention = F.smooth_l1_loss(
                torch.log(
                    output["depth"].clamp_min(1e-5)
                ),
                torch.log(
                    output["coarse_depth_half"].clamp_min(
                        1e-5
                    )
                ),
                beta=0.05,
            )
            visibility_logits = torch.logit(
                output["visibility"].clamp(1e-4, 1 - 1e-4)
            )
            visibility_target = output[
                "cost_visibility"
            ].detach()
            visibility_loss = F.binary_cross_entropy_with_logits(
                visibility_logits,
                visibility_target,
            )
            loss = (
                anchor_loss
                + args.endpoint_weight * endpoint_loss
                + args.dense_feature_weight
                * dense_feature_loss
                + args.dense_photo_weight
                * dense_photo_loss
                + args.smooth_weight * smooth
                + args.coarse_weight * coarse_retention
                + args.visibility_weight * visibility_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                train_parameters,
                5.0,
            )
            optimizer.step()
            if step % 25 == 0:
                record = {
                    "event": "step",
                    "epoch": epoch,
                    "step": step,
                    "loss": float(loss.detach()),
                    "anchor": float(anchor_loss.detach()),
                    "endpoint": float(endpoint_loss.detach()),
                    "dense_feature": float(
                        dense_feature_loss.detach()
                    ),
                    "dense_photo": float(
                        dense_photo_loss.detach()
                    ),
                    "smooth": float(smooth.detach()),
                    "visibility": float(
                        visibility.mean().detach()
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
                metrics = evaluate_refiner(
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
                score = metrics["dense_score"]
                endpoint_median = metrics[
                    "endpoint_error_median_px"
                ]
                if (
                    score is not None
                    and endpoint_median is not None
                    and endpoint_median <= 3.0
                    and score < best_score
                ):
                    best_score = score
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": vars(args),
                            "base_config": model.base_config,
                            "step": step,
                            "metrics": metrics,
                        },
                        model_path,
                    )
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": vars(args),
                        "base_config": model.base_config,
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
                "best_score": best_score,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
