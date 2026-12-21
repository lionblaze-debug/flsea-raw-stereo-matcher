from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import (
    auroc,
    evenly_spaced_rows,
)
from arc_depth.p1_data import (
    build_undistort_maps,
    load_depth,
)
from arc_depth.stereo_matcher import (
    StereoCostVolumeNet,
    StereoCostVolumeRefiner,
)
from diagnose_depth_geometry import analyze_frame
from train_stereo_costvolume_matcher import (
    direct_triangulation,
    load_undistorted_u8,
    project_to_right,
    read_jsonl,
    right_path,
    sample_map,
)
from audit_epipolar_line_matcher import mutual_sift_matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate dense boundary behavior of the from-scratch stereo "
            "cost-volume matcher"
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
        "--run-root",
        type=Path,
        default=Path(
            "/project/liuziang/ARC-Depth/runs/"
            "STEREO_MATCHER_PILOT"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--frames-per-fold", type=int, default=32)
    parser.add_argument(
        "--manifest-name",
        default="val_eval.jsonl",
    )
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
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


def abs_rel(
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


def main() -> int:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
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
    left_k = torch.from_numpy(left_k_np[None]).float().to(device)
    right_k = torch.from_numpy(right_k_np[None]).float().to(device)
    transform = torch.from_numpy(transform_np[None]).float().to(device)
    report = {"folds": {}}
    for fold in args.folds:
        checkpoint_path = args.run_root / f"fold{fold}/best.pt"
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )
        config = checkpoint["config"]
        if "base_config" in checkpoint:
            model = StereoCostVolumeRefiner(
                base_config=checkpoint["base_config"],
                num_offsets=17,
                half_width=8,
            ).to(device)
        else:
            model = StereoCostVolumeNet(
                num_depth_bins=int(config["num_depth_bins"]),
                min_depth=float(config["min_depth"]),
                max_depth=float(config["max_depth"]),
            ).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        records = evenly_spaced_rows(
            read_jsonl(
                args.project_root
                / "manifests_protocols/folds"
                / f"fold{fold}/{args.manifest_name}"
            ),
            args.frames_per_fold,
        )
        rows = []
        endpoint_errors = []
        boundary_endpoint_errors = []
        endpoint_count = 0
        with torch.no_grad():
            for record in records:
                image_key = str(record["image"])
                left_u8 = load_undistorted_u8(
                    args.root / image_key,
                    left_maps,
                    args.height,
                    args.width,
                )
                right_u8 = load_undistorted_u8(
                    right_path(args.root, image_key),
                    right_maps,
                    args.height,
                    args.width,
                )
                left = (
                    torch.from_numpy(left_u8)
                    .permute(2, 0, 1)
                    .float()
                    .unsqueeze(0)
                    .to(device)
                    / 255.0
                )
                right = (
                    torch.from_numpy(right_u8)
                    .permute(2, 0, 1)
                    .float()
                    .unsqueeze(0)
                    .to(device)
                    / 255.0
                )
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
                entropy = F.interpolate(
                    output["entropy"],
                    size=(args.height, args.width),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
                gt = load_depth(
                    args.root / record["depth"],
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
                boundary = boundary_mask(gt)
                valid = (
                    np.isfinite(gt)
                    & np.isfinite(prediction)
                    & (gt > 0)
                    & (prediction > 0)
                )
                median_scale = float(
                    np.median(
                        gt[valid] / prediction[valid]
                    )
                )
                scaled_prediction = prediction * median_scale
                geometry = analyze_frame(
                    left_u8.astype(np.float32).transpose(2, 0, 1)
                    / 255.0,
                    gt,
                    scaled_prediction,
                )
                if geometry is None:
                    continue
                left_gray = cv2.cvtColor(
                    left_u8,
                    cv2.COLOR_RGB2GRAY,
                )
                right_gray = cv2.cvtColor(
                    right_u8,
                    cv2.COLOR_RGB2GRAY,
                )
                points_left, points_right, _ = mutual_sift_matches(
                    left_gray,
                    right_gray,
                    4000,
                )
                if len(points_left) >= 12:
                    (
                        _,
                        _,
                        _,
                        endpoint_valid,
                    ) = direct_triangulation(
                        points_left,
                        points_right,
                        left_k_np,
                        right_k_np,
                        calibration.stereo_t_c1_c2,
                        1.5,
                        0.5,
                        12.0,
                    )
                    points_left = points_left[
                        endpoint_valid
                    ]
                    points_right = points_right[
                        endpoint_valid
                    ]
                    if len(points_left) > 0:
                        points_tensor = torch.from_numpy(
                            points_left.astype(np.float32)
                        )[None].to(device)
                        depth_points = sample_map(
                            output["depth"],
                            points_tensor,
                            args.width,
                            args.height,
                        ).squeeze(-1)
                        projected = project_to_right(
                            points_tensor,
                            depth_points,
                            left_k,
                            right_k,
                            transform,
                        )
                        expected = torch.from_numpy(
                            points_right.astype(np.float32)
                        )[None].to(device)
                        endpoint_error = torch.linalg.norm(
                            projected - expected,
                            dim=-1,
                        )[0].cpu().numpy()
                        endpoint_errors.extend(
                            endpoint_error.tolist()
                        )
                        endpoint_count += len(endpoint_error)
                        px = np.clip(
                            np.round(points_left[:, 0]).astype(int),
                            0,
                            args.width - 1,
                        )
                        py = np.clip(
                            np.round(points_left[:, 1]).astype(int),
                            0,
                            args.height - 1,
                        )
                        in_boundary = boundary[py, px]
                        boundary_endpoint_errors.extend(
                            endpoint_error[in_boundary].tolist()
                        )
                # Boundary localization: predicted log-gradient ranking
                # against the GT boundary band.
                log_pred = np.log(
                    np.maximum(scaled_prediction, 1e-6)
                ).astype(np.float32)
                gx = cv2.Sobel(log_pred, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(log_pred, cv2.CV_32F, 0, 1, ksize=3)
                gradient = np.sqrt(gx * gx + gy * gy)
                interior = valid.copy()
                interior[:, :-1] &= valid[:, 1:]
                interior[:, 1:] &= valid[:, :-1]
                interior[:-1, :] &= valid[1:, :]
                interior[1:, :] &= valid[:-1, :]
                boundary_pixels = boundary & interior
                local_auc = (
                    auroc(
                        boundary_pixels[interior],
                        gradient[interior],
                    )
                    if boundary_pixels[interior].sum() >= 20
                    and (~boundary_pixels[interior]).sum() >= 20
                    else None
                )
                rows.append(
                    {
                        "image": image_key,
                        "raw_abs_rel": abs_rel(
                            prediction,
                            gt,
                            valid,
                        ),
                        "scaled_abs_rel": abs_rel(
                            scaled_prediction,
                            gt,
                            valid,
                        ),
                        "scaled_boundary_abs_rel": abs_rel(
                            scaled_prediction,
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
                        "boundary_entropy_below_0p3": float(
                            np.mean(
                                entropy[boundary] < 0.3
                            )
                        )
                        if boundary.any()
                        else None,
                        "valid_fraction": float(
                            valid.mean()
                        ),
                    }
                )
        summary = {"frames": len(rows)}
        for key in (
            "raw_abs_rel",
            "scaled_abs_rel",
            "scaled_boundary_abs_rel",
            "edge_recall",
            "texture_leak",
            "boundary_gradient_auroc",
            "boundary_entropy_below_0p5",
            "boundary_entropy_below_0p3",
            "valid_fraction",
        ):
            values = [
                float(row[key])
                for row in rows
                if row.get(key) is not None
                and np.isfinite(float(row[key]))
            ]
            summary[key] = (
                float(np.mean(values)) if values else None
            )
        endpoint_array = np.asarray(
            endpoint_errors,
            dtype=np.float64,
        )
        boundary_endpoint_array = np.asarray(
            boundary_endpoint_errors,
            dtype=np.float64,
        )
        summary.update(
            {
                "endpoint_points": endpoint_count,
                "endpoint_error_median_px": (
                    float(np.median(endpoint_array))
                    if len(endpoint_array)
                    else None
                ),
                "endpoint_hit_at_2px": (
                    float(np.mean(endpoint_array <= 2.0))
                    if len(endpoint_array)
                    else None
                ),
                "endpoint_hit_at_5px": (
                    float(np.mean(endpoint_array <= 5.0))
                    if len(endpoint_array)
                    else None
                ),
                "boundary_endpoint_points": len(
                    boundary_endpoint_array
                ),
                "boundary_endpoint_error_median_px": (
                    float(
                        np.median(boundary_endpoint_array)
                    )
                    if len(boundary_endpoint_array)
                    else None
                ),
                "boundary_endpoint_hit_at_5px": (
                    float(
                        np.mean(
                            boundary_endpoint_array <= 5.0
                        )
                    )
                    if len(boundary_endpoint_array)
                    else None
                ),
            }
        )
        report["folds"][f"fold{fold}"] = {
            "checkpoint": str(checkpoint_path),
            "summary": summary,
            "rows": rows,
        }
        args.out.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "event": "fold_done",
                    "fold": fold,
                    "summary": summary,
                },
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
