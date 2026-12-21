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


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.p1_data import load_depth
from arc_depth.raw_stereo import (
    normalize_independently,
    raw_right_path,
    read_raw_rgb,
    undistort_then_resize,
    undistort_then_resize_depth,
)
from arc_depth.raw_stereo_matcher import (
    SeparateStereoCostVolumeNet,
)
from train_stereo_costvolume_matcher import (
    boundary_mask,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline GT visibility/decomposition audit for stereo matcher "
            "cost volumes; GT is never used for training"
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
        "--shared-checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--separate-checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--manifest-name",
        default="val_eval.jsonl",
    )
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def scaled_camera_matrix(
    camera_k: np.ndarray,
    source_width: int,
    source_height: int,
    width: int,
    height: int,
) -> np.ndarray:
    output = np.asarray(camera_k, dtype=np.float64).copy()
    scale_x = float(width) / float(source_width)
    scale_y = float(height) / float(source_height)
    output[0, 0] *= scale_x
    output[1, 1] *= scale_y
    output[0, 2] = (output[0, 2] + 0.5) * scale_x - 0.5
    output[1, 2] = (output[1, 2] + 0.5) * scale_y - 0.5
    return output


def right_depth_path(root: Path, left_relative: str) -> Path:
    relative = left_relative.replace(
        "/depth/LFT/",
        "/depth/RGT/",
    )
    path = Path(relative)
    name = path.name.replace("LFT_", "RGT_", 1)
    return root / path.with_name(name)


def visibility_masks(
    left_depth: np.ndarray,
    right_depth: np.ndarray,
    left_k: np.ndarray,
    right_k: np.ndarray,
    transform_meters: np.ndarray,
) -> dict[str, np.ndarray]:
    height, width = left_depth.shape
    valid_left = (
        np.isfinite(left_depth)
        & (left_depth > 0.5)
        & (left_depth < 12.0)
    )
    valid_right = (
        np.isfinite(right_depth)
        & (right_depth > 0.0)
    )
    y, x = np.mgrid[0:height, 0:width]
    pixels = np.stack(
        [x.reshape(-1), y.reshape(-1), np.ones(x.size)],
        axis=0,
    ).astype(np.float64)
    rays = np.linalg.inv(left_k) @ pixels
    depth_flat = left_depth.reshape(-1).astype(np.float64)
    points_left = rays * depth_flat[None]
    rotation = transform_meters[:3, :3]
    translation = transform_meters[:3, 3:4]
    points_right = rotation @ points_left + translation
    projected = right_k @ points_right
    z_right = points_right[2]
    safe_z = np.maximum(projected[2], 1e-8)
    u = projected[0] / safe_z
    v = projected[1] / safe_z
    in_bounds_raw = (
        valid_left.reshape(-1)
        & (z_right > 1e-4)
        & (u >= 0)
        & (u <= width - 1)
        & (v >= 0)
        & (v <= height - 1)
    )
    u_index = np.clip(
        np.round(u).astype(np.int64),
        0,
        width - 1,
    )
    v_index = np.clip(
        np.round(v).astype(np.int64),
        0,
        height - 1,
    )
    right_value = right_depth[
        v_index,
        u_index,
    ].astype(np.float64)
    right_valid = (
        in_bounds_raw
        & valid_right[v_index, u_index]
        & (right_value > 0)
    )
    ratio = np.full(depth_flat.shape, np.nan)
    ratio[right_valid] = (
        right_value[right_valid] / z_right[right_valid]
    )
    log_ratio = np.full(depth_flat.shape, np.nan)
    log_ratio[right_valid] = np.log(
        ratio[right_valid].clip(1e-8)
    )

    z_buffer = np.full(height * width, np.inf)
    scatter_index = (
        v_index * width + u_index
    )
    np.minimum.at(
        z_buffer,
        scatter_index[right_valid],
        z_right[right_valid],
    )
    z_at_projection = np.full(
        depth_flat.shape,
        np.inf,
    )
    z_at_projection[right_valid] = z_buffer[
        scatter_index[right_valid]
    ]
    occluded_by_zbuffer = (
        right_valid
        & (z_at_projection < z_right * 0.92)
    )
    occluded_by_right_depth = (
        right_valid
        & (ratio < 0.82)
    )
    occluded = occluded_by_zbuffer | occluded_by_right_depth
    consistent = (
        right_valid
        & np.isfinite(log_ratio)
        & (np.abs(log_ratio) <= 0.20)
        & ~occluded_by_zbuffer
    )
    visible = consistent & ~occluded
    mismatch = (
        right_valid
        & ~visible
        & ~occluded
    )
    out_of_view = valid_left.reshape(-1) & ~in_bounds_raw
    result = {
        "visible": visible.reshape(height, width),
        "occluded": occluded.reshape(height, width),
        "mismatch": mismatch.reshape(height, width),
        "out_of_view": out_of_view.reshape(height, width),
        "valid_left": valid_left,
    }
    return result


def resize_mask(
    mask: np.ndarray,
    height: int,
    width: int,
    threshold: float,
) -> np.ndarray:
    area = cv2.resize(
        mask.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    return area >= threshold


def summary_values(values: list[float | None]) -> dict:
    clean = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    if not clean:
        return {
            "frames": 0,
            "mean": None,
            "median": None,
            "q25": None,
            "q75": None,
        }
    return {
        "frames": len(clean),
        "mean": float(np.mean(clean)),
        "median": float(np.median(clean)),
        "q25": float(np.quantile(clean, 0.25)),
        "q75": float(np.quantile(clean, 0.75)),
    }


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
    if int(selected.sum()) < 50:
        return None
    return float(
        np.mean(
            np.abs(
                prediction[selected] - target[selected]
            )
            / target[selected]
        )
    )


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> SeparateStereoCostVolumeNet:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )
    config = checkpoint["config"]
    model = SeparateStereoCostVolumeNet(
        num_depth_bins=int(config["num_depth_bins"]),
        min_depth=float(config["min_depth"]),
        max_depth=float(config["max_depth"]),
        shared_encoder=bool(
            config.get("shared_encoder", False)
        ),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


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
    source_width = calibration.width
    source_height = calibration.height
    left_k_np = scaled_camera_matrix(
        calibration.left_k,
        source_width,
        source_height,
        args.width,
        args.height,
    ).astype(np.float32)
    right_k_np = scaled_camera_matrix(
        calibration.right_k,
        source_width,
        source_height,
        args.width,
        args.height,
    ).astype(np.float32)
    transform_np = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float64,
    ).copy()
    transform_np[:3, 3] /= 1000.0
    left_k = torch.from_numpy(
        left_k_np[None]
    ).float().to(device)
    right_k = torch.from_numpy(
        right_k_np[None]
    ).float().to(device)
    transform = torch.from_numpy(
        transform_np[None]
    ).float().to(device)

    models = {
        "shared": load_model(args.shared_checkpoint, device),
        "separate": load_model(
            args.separate_checkpoint,
            device,
        ),
    }
    manifest = (
        args.project_root
        / "manifests_protocols/folds"
        / f"fold{args.fold}"
        / args.manifest_name
    )
    records = evenly_spaced_rows(
        read_jsonl(manifest),
        args.frames,
    )
    model_rows: dict[str, list[dict]] = {
        name: [] for name in models
    }
    frame_rows = []

    with torch.no_grad():
        for record in records:
            image_key = str(record["image"])
            left_path = args.root / image_key
            right_path = raw_right_path(
                args.root,
                image_key,
            )
            if not right_path.exists():
                continue
            left_raw, _ = read_raw_rgb(left_path)
            right_raw, _ = read_raw_rgb(right_path)
            left_image = normalize_independently(
                undistort_then_resize(
                    left_raw,
                    calibration.left_k,
                    calibration.left_dist,
                    args.width,
                    args.height,
                )
            )
            right_image = normalize_independently(
                undistort_then_resize(
                    right_raw,
                    calibration.right_k,
                    calibration.right_dist,
                    args.width,
                    args.height,
                )
            )
            left_depth_path = (
                args.root / record["depth"]
            )
            right_depth_file = right_depth_path(
                args.root,
                record["depth"],
            )
            if not right_depth_file.exists():
                continue
            left_depth_raw = tifffile.imread(
                str(left_depth_path)
            ).astype(np.float32)
            right_depth_raw = tifffile.imread(
                str(right_depth_file)
            ).astype(np.float32)
            left_depth = undistort_then_resize_depth(
                left_depth_raw,
                calibration.left_k,
                calibration.left_dist,
                args.width,
                args.height,
            )
            right_depth = undistort_then_resize_depth(
                right_depth_raw,
                calibration.right_k,
                calibration.right_dist,
                args.width,
                args.height,
            )
            visibility = visibility_masks(
                left_depth,
                right_depth,
                left_k_np,
                right_k_np,
                transform_np,
            )
            boundary = boundary_mask(left_depth)
            categories = {
                "visible_boundary": (
                    visibility["visible"] & boundary
                ),
                "occluded_boundary": (
                    visibility["occluded"] & boundary
                ),
                "mismatch_boundary": (
                    visibility["mismatch"] & boundary
                ),
                "visible_smooth": (
                    visibility["visible"]
                    & ~boundary
                    & (left_depth > 0)
                ),
                "excluded_boundary": (
                    boundary
                    & ~visibility["visible"]
                    & ~visibility["occluded"]
                    & ~visibility["mismatch"]
                ),
                "out_of_view_boundary": (
                    boundary & visibility["out_of_view"]
                ),
                "right_invalid_boundary": (
                    boundary
                    & ~visibility["visible"]
                    & ~visibility["occluded"]
                    & ~visibility["mismatch"]
                    & ~visibility["out_of_view"]
                ),
                "boundary_all": boundary,
            }
            frame_rows.append(
                {
                    "fold": args.fold,
                    "image": image_key,
                    "category_pixels": {
                        name: int(mask.sum())
                        for name, mask in categories.items()
                    },
                }
            )

            left_tensor = (
                torch.from_numpy(
                    left_image.transpose(2, 0, 1)
                )
                .float()
                .unsqueeze(0)
                .to(device)
            )
            right_tensor = (
                torch.from_numpy(
                    right_image.transpose(2, 0, 1)
                )
                .float()
                .unsqueeze(0)
                .to(device)
            )
            for model_name, model in models.items():
                output = model(
                    left_tensor,
                    right_tensor,
                    left_k,
                    right_k,
                    transform,
                )
                predictions = output["depth"]
                probabilities = output["probabilities"][0]
                logits = output["logits"][0]
                entropy = output["entropy"][0, 0]
                cost_volume = output["cost_volume"][0]
                feature_height = predictions.shape[-2]
                feature_width = predictions.shape[-1]
                full_prediction = F.interpolate(
                    predictions,
                    size=(args.height, args.width),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
                valid_full = (
                    np.isfinite(left_depth)
                    & np.isfinite(full_prediction)
                    & (left_depth > 0)
                    & (full_prediction > 0)
                )
                if int(valid_full.sum()) < 100:
                    continue
                scale = float(
                    np.median(
                        left_depth[valid_full]
                        / full_prediction[valid_full]
                    )
                )
                scaled_prediction = full_prediction * scale
                gt_feature = cv2.resize(
                    left_depth,
                    (feature_width, feature_height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)
                gt_inverse = 1.0 / np.maximum(
                    gt_feature,
                    1e-6,
                )
                inverse_bins = (
                    model.inverse_depth_bins
                    .detach()
                    .cpu()
                    .numpy()
                )
                bin_step = float(
                    inverse_bins[1] - inverse_bins[0]
                )
                gt_bin_float = (
                    gt_inverse - float(inverse_bins[0])
                ) / max(bin_step, 1e-8)
                gt_bin = np.clip(
                    np.round(gt_bin_float).astype(np.int64),
                    0,
                    len(inverse_bins) - 1,
                )
                prob_np = probabilities.cpu().numpy()
                logits_np = logits.cpu().numpy()
                entropy_np = entropy.cpu().numpy()
                cost_np = cost_volume.mean(dim=0).cpu().numpy()
                # Move to (H, W, C) only for indexing.
                prob_hwc = np.moveaxis(prob_np, 0, -1)
                logits_hwc = np.moveaxis(logits_np, 0, -1)
                cost_hwc = np.moveaxis(cost_np, 0, -1)
                yy, xx = np.mgrid[
                    0:feature_height,
                    0:feature_width,
                ]
                gt_probability = prob_hwc[
                    yy, xx, gt_bin
                ]
                top1 = logits_hwc.argmax(axis=-1)
                top1_distance = np.abs(
                    top1 - gt_bin
                ).astype(np.float32)
                cost_argmin = cost_hwc.argmin(axis=-1)
                cost_argmin_distance = np.abs(
                    cost_argmin - gt_bin
                ).astype(np.float32)
                pred_feature = predictions[
                    0, 0
                ].cpu().numpy()
                feature_log_error = np.abs(
                    np.log(
                        np.maximum(pred_feature, 1e-6)
                        / np.maximum(gt_feature, 1e-6)
                    )
                )

                for category_name, category_mask in categories.items():
                    feature_mask = resize_mask(
                        category_mask,
                        feature_height,
                        feature_width,
                        0.10
                        if "boundary" in category_name
                        else 0.90,
                    ) & np.isfinite(gt_feature) & (gt_feature > 0)
                    full_mask = category_mask
                    row = {
                        "image": image_key,
                        "category": category_name,
                        "full_pixels": int(
                            full_mask.sum()
                        ),
                        "feature_pixels": int(
                            feature_mask.sum()
                        ),
                        "full_abs_rel": absolute_relative_error(
                            scaled_prediction,
                            left_depth,
                            full_mask,
                        ),
                    }
                    if feature_mask.sum() >= 10:
                        row.update(
                            {
                                "top1_within_1_bin": float(
                                    np.mean(
                                        top1_distance[
                                            feature_mask
                                        ]
                                        <= 1.0
                                    )
                                ),
                                "top1_within_2_bins": float(
                                    np.mean(
                                        top1_distance[
                                            feature_mask
                                        ]
                                        <= 2.0
                                    )
                                ),
                                "cost_argmin_within_1_bin": float(
                                    np.mean(
                                        cost_argmin_distance[
                                            feature_mask
                                        ]
                                        <= 1.0
                                    )
                                ),
                                "gt_bin_probability": float(
                                    np.mean(
                                        gt_probability[
                                            feature_mask
                                        ]
                                    )
                                ),
                                "entropy": float(
                                    np.mean(
                                        entropy_np[
                                            feature_mask
                                        ]
                                    )
                                ),
                                "feature_abs_log_error": float(
                                    np.mean(
                                        feature_log_error[
                                            feature_mask
                                        ]
                                    )
                                ),
                            }
                        )
                    model_rows[model_name].append(row)

    result = {
        "protocol": {
            "purpose": (
                "offline GT z-buffer visibility attribution; GT is used "
                "only for evaluation, not training"
            ),
            "fold": args.fold,
            "manifest_name": args.manifest_name,
            "frames": len(frame_rows),
            "width": args.width,
            "height": args.height,
            "visibility_tolerance_log_ratio": 0.20,
            "z_buffer_occlusion_factor": 0.92,
            "right_depth_occlusion_ratio": 0.82,
        },
        "category_pixels": {
            name: int(
                sum(
                    row["category_pixels"][name]
                    for row in frame_rows
                )
            )
            for name in (
                "visible_boundary",
                "occluded_boundary",
                "mismatch_boundary",
                "visible_smooth",
                "excluded_boundary",
                "out_of_view_boundary",
                "right_invalid_boundary",
                "boundary_all",
            )
        },
        "models": {},
        "frames": frame_rows,
    }
    for model_name, rows in model_rows.items():
        model_summary = {"checkpoint": str(
            args.shared_checkpoint
            if model_name == "shared"
            else args.separate_checkpoint
        )}
        for category in (
            "visible_boundary",
            "occluded_boundary",
            "mismatch_boundary",
            "visible_smooth",
            "excluded_boundary",
            "out_of_view_boundary",
            "right_invalid_boundary",
            "boundary_all",
        ):
            category_rows = [
                row for row in rows if row["category"] == category
            ]
            model_summary[category] = {
                "full_pixels": int(
                    sum(row["full_pixels"] for row in category_rows)
                ),
                "feature_pixels": int(
                    sum(
                        row["feature_pixels"]
                        for row in category_rows
                    )
                ),
                "full_abs_rel": summary_values(
                    [
                        row.get("full_abs_rel")
                        for row in category_rows
                    ]
                ),
            }
            for key in (
                "top1_within_1_bin",
                "top1_within_2_bins",
                "cost_argmin_within_1_bin",
                "gt_bin_probability",
                "entropy",
                "feature_abs_log_error",
            ):
                model_summary[category][key] = summary_values(
                    [row.get(key) for row in category_rows]
                )
        result["models"][model_name] = model_summary

    args.out.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["category_pixels"], indent=2))
    for model_name in ("shared", "separate"):
        print(model_name)
        for category in (
            "visible_boundary",
            "occluded_boundary",
            "mismatch_boundary",
            "visible_smooth",
            "excluded_boundary",
            "out_of_view_boundary",
            "right_invalid_boundary",
            "boundary_all",
        ):
            entry = result["models"][model_name][category]
            print(
                category,
                {
                    "pixels": entry["full_pixels"],
                    "abs_rel": entry["full_abs_rel"]["mean"],
                    "top1_1": entry["top1_within_1_bin"]["mean"],
                    "top1_2": entry["top1_within_2_bins"]["mean"],
                    "entropy": entry["entropy"]["mean"],
                },
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
