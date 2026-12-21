from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.raw_stereo_matcher import SeparateStereoCostVolumeNet
from audit_bidirectional_visibility import load_matcher
from audit_crossline_complementarity import endpoint_arrays
from audit_stereo_visibility_boundary import scaled_camera_matrix
from train_raw_separate_stereo_matcher import (
    prepare_raw_frames,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render representative calibrated raw-stereo predictions "
            "with per-frame dense and endpoint metrics."
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
    )
    parser.add_argument("--arm-label", default="ace02")
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames-per-scene", type=int, default=6)
    parser.add_argument("--keep-per-scene", type=int, default=2)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def evenly_spaced(
    rows: list[dict],
    count: int,
) -> list[dict]:
    if len(rows) <= count:
        return list(rows)
    indices = np.linspace(
        0,
        len(rows) - 1,
        num=count,
    ).round().astype(int)
    return [rows[int(index)] for index in indices]


def gradient_correlation(
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
) -> float | None:
    if int(valid.sum()) < 1000:
        return None
    log_gt = np.log(np.clip(gt, 1e-6, None)).astype(np.float32)
    log_pred = np.log(np.clip(pred, 1e-6, None)).astype(np.float32)
    gx_gt = np.zeros_like(log_gt)
    gy_gt = np.zeros_like(log_gt)
    gx_pred = np.zeros_like(log_pred)
    gy_pred = np.zeros_like(log_pred)
    gx_gt[:, 1:] = np.diff(log_gt, axis=1)
    gy_gt[1:, :] = np.diff(log_gt, axis=0)
    gx_pred[:, 1:] = np.diff(log_pred, axis=1)
    gy_pred[1:, :] = np.diff(log_pred, axis=0)
    grad_gt = np.sqrt(gx_gt * gx_gt + gy_gt * gy_gt)
    grad_pred = np.sqrt(
        gx_pred * gx_pred + gy_pred * gy_pred
    )
    mask = valid.copy()
    mask[:, 0] = False
    mask[0, :] = False
    x = grad_gt[mask]
    y = grad_pred[mask]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(spearmanr(x, y).statistic)


def evaluate_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
) -> tuple[dict[str, float | int | None], np.ndarray, np.ndarray]:
    valid = (
        np.isfinite(gt)
        & np.isfinite(pred)
        & (gt > 0)
        & (pred > 0)
    )
    if int(valid.sum()) < 100:
        raise ValueError("prediction has too few valid pixels")
    scale = float(
        np.median(gt[valid] / pred[valid])
    )
    scaled = pred * scale
    abs_rel = float(
        np.mean(
            np.abs(scaled[valid] - gt[valid])
            / gt[valid]
        )
    )
    ratio = np.maximum(
        gt[valid] / scaled[valid],
        scaled[valid] / gt[valid],
    )
    d1 = float(np.mean(ratio < 1.25))
    log_depth = np.log(scaled[valid])
    dynamic_range = float(
        np.quantile(log_depth, 0.98)
        - np.quantile(log_depth, 0.02)
    )
    metrics = {
        "scale": scale,
        "scaled_abs_rel": abs_rel,
        "d1": d1,
        "log_depth_range": dynamic_range,
        "gt_gradient_spearman": gradient_correlation(
            gt,
            scaled,
            valid,
        ),
        "valid_fraction": float(valid.mean()),
    }
    return metrics, valid, scaled


def save_figure(
    output_path: Path,
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
    metrics: dict[str, float | int | None],
    scene: str,
    frame_id: int,
    arm_label: str,
) -> None:
    gt_show = np.where(valid, gt, np.nan)
    pred_show = np.where(valid, pred, np.nan)
    rel_err = np.full_like(gt, np.nan, dtype=np.float32)
    rel_err[valid] = np.abs(
        pred[valid] - gt[valid]
    ) / gt[valid]
    depth_values = np.concatenate(
        [
            gt[valid],
            pred[valid],
        ]
    )
    vmin = max(float(np.quantile(depth_values, 0.02)), 1e-3)
    vmax = max(float(np.quantile(depth_values, 0.98)), vmin * 1.01)

    fig = plt.figure(
        figsize=(19.5, 4.0),
        constrained_layout=True,
        facecolor="white",
    )
    grid = fig.add_gridspec(
        1,
        6,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 1.0, 0.055),
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(5)]
    colorbar_axis = fig.add_subplot(grid[0, 5])
    depth_norm = LogNorm(vmin=vmin, vmax=vmax)
    depth_cmap = plt.get_cmap("magma").copy()
    depth_cmap.set_bad("#262626")
    error_cmap = plt.get_cmap("inferno").copy()
    error_cmap.set_bad("#262626")

    axes[0].imshow(np.clip(left_rgb, 0.0, 1.0))
    axes[0].set_title("Raw left RGB", fontsize=12)
    axes[1].imshow(np.clip(right_rgb, 0.0, 1.0))
    axes[1].set_title("Raw right RGB", fontsize=12)
    im_depth = axes[2].imshow(
        gt_show,
        cmap=depth_cmap,
        norm=depth_norm,
    )
    axes[2].set_title("GT depth", fontsize=12)
    axes[3].imshow(
        pred_show,
        cmap=depth_cmap,
        norm=depth_norm,
    )
    axes[3].set_title("Predicted depth", fontsize=12)
    axes[4].imshow(
        rel_err,
        cmap=error_cmap,
        vmin=0.0,
        vmax=0.5,
    )
    axes[4].set_title("Relative error (clipped at 0.5)", fontsize=12)
    for axis in axes:
        axis.set_axis_off()

    colorbar = fig.colorbar(im_depth, cax=colorbar_axis)
    colorbar.set_label("Depth (m, log scale)", fontsize=10)
    endpoint_median = metrics.get("endpoint_median_px")
    endpoint_text = (
        f"{endpoint_median:.2f} px"
        if endpoint_median is not None
        else "n/a"
    )
    fig.suptitle(
        (
            f"Calibrated Raw Stereo Matcher ({arm_label}) | {scene} | "
            f"frame {frame_id} | "
            f"Scaled AbsRel {metrics['scaled_abs_rel']:.3f} | "
            f"Endpoint median {endpoint_text}"
        ),
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(
        output_path,
        dpi=170,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if args.device == "auto"
        else torch.device(args.device)
    )
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    left_k_np = scaled_camera_matrix(
        calibration.left_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    )
    right_k_np = scaled_camera_matrix(
        calibration.right_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    )
    transform_np = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float64,
    ).copy()
    transform_np[:3, 3] /= 1000.0
    left_k = torch.from_numpy(left_k_np[None]).float().to(device)
    right_k = torch.from_numpy(right_k_np[None]).float().to(device)
    transform = torch.from_numpy(
        transform_np[None]
    ).float().to(device)

    manifest = (
        args.manifest
        if args.manifest is not None
        else (
            args.project_root
            / "manifests_protocols"
            / "within3_temporal"
            / "test_eval_valid.jsonl"
        )
    )
    all_rows = read_jsonl(manifest)
    model = load_matcher(args.checkpoint, device)
    sift_args = argparse.Namespace(
        root=args.root,
        width=args.width,
        height=args.height,
        max_sift_features=4000,
        ratio=0.75,
        min_points=12,
        min_depth=0.5,
        max_depth=12.0,
        sampson_px=1.5,
        reprojection_px=1.5,
        soft_filter_scale=0.75,
        boundary_anchor_weight=2.0,
        boundary_neighbor_radius=48.0,
        boundary_depth_ratio=1.25,
        max_points=256,
        decouple_boundary_anchor_weight=False,
    )
    records = []
    with torch.no_grad():
        for scene in ("canyon1", "canyon2", "rock_garden2"):
            scene_rows = [
                row
                for row in all_rows
                if str(row.get("scene")) == scene
            ]
            candidate_rows = evenly_spaced(
                scene_rows,
                args.frames_per_scene + 2,
            )
            frames = prepare_raw_frames(
                candidate_rows,
                sift_args,
                calibration,
                left_k_np,
                right_k_np,
                transform_np,
                include_gt=True,
            )
            frame_id_by_key = {
                str(row["image"]): int(row["frame_id"])
                for row in candidate_rows
            }
            scene_results = []
            for frame in frames:
                if frame.gt_depth is None:
                    continue
                left = torch.from_numpy(
                    frame.left.transpose(2, 0, 1)
                ).float().unsqueeze(0).to(device)
                right = torch.from_numpy(
                    frame.right.transpose(2, 0, 1)
                ).float().unsqueeze(0).to(device)
                output = model(
                    left,
                    right,
                    left_k,
                    right_k,
                    transform,
                )
                prediction = F.interpolate(
                    output["depth"],
                    size=(args.height, args.width),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
                metrics, valid, scaled = evaluate_prediction(
                    prediction,
                    frame.gt_depth,
                )
                errors, boundary_errors = endpoint_arrays(
                    prediction,
                    frame,
                    left_k_np,
                    right_k_np,
                    transform_np,
                    align_to_sparse=False,
                )
                metrics["endpoint_points"] = int(len(errors))
                metrics["endpoint_median_px"] = (
                    float(np.median(errors))
                    if len(errors)
                    else None
                )
                metrics["endpoint_hit_at_5px"] = (
                    float(np.mean(errors <= 5.0))
                    if len(errors)
                    else None
                )
                metrics["boundary_endpoint_points"] = int(
                    len(boundary_errors)
                )
                metrics["boundary_endpoint_median_px"] = (
                    float(np.median(boundary_errors))
                    if len(boundary_errors)
                    else None
                )
                metrics["scene"] = scene
                metrics["image"] = frame.image_key
                frame_id = frame_id_by_key[frame.image_key]
                metrics["frame_id"] = frame_id
                endpoint_penalty = float(
                    metrics["endpoint_median_px"]
                    if metrics["endpoint_median_px"] is not None
                    else 10.0
                )
                metrics["quality_score"] = float(
                    metrics["scaled_abs_rel"]
                    + 0.02 * endpoint_penalty
                    + 0.015
                    / max(
                        float(metrics["log_depth_range"]),
                        0.1,
                    )
                )
                scene_results.append(
                    (
                        metrics,
                        frame,
                        scaled,
                        valid,
                    )
                )
            selected = sorted(
                scene_results,
                key=lambda item: item[0]["quality_score"],
            )[: args.keep_per_scene]
            for metrics, frame, scaled, valid in selected:
                filename = (
                    f"raw_{metrics['scene']}_"
                    f"frame{int(metrics['frame_id']):06d}.png"
                )
                output_path = args.out / filename
                save_figure(
                    output_path,
                    frame.left,
                    frame.right,
                    frame.gt_depth,
                    scaled,
                    valid,
                    metrics,
                    str(metrics["scene"]),
                    int(metrics["frame_id"]),
                    args.arm_label,
                )
                metrics["file"] = filename
                records.append(metrics)

    summary = {
        "method": "Calibrated Raw Stereo Matcher",
        "arm": args.arm_label,
        "checkpoint": str(args.checkpoint),
        "manifest": str(manifest),
        "resolution": [args.height, args.width],
        "examples": records,
    }
    (args.out / "metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

