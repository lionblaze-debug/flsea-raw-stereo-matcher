from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import (
    epipolar_distance,
    evenly_spaced_rows,
)
from arc_depth.raw_stereo import (
    image_statistics,
    normalize_independently,
    prepare_depth_like_image,
    raw_right_path,
    read_raw_rgb,
    resize_then_undistort,
    to_gray_uint8,
    undistort_then_resize,
)
from train_stereo_costvolume_matcher import read_jsonl, unique_target_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit independent raw left/right preprocessing and calibrated "
            "pair filtering without training"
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
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
    )
    parser.add_argument("--frames-per-fold", type=int, default=8)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-features", type=int, default=4000)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument(
        "--sampson-px",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--reprojection-px",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--strict-px",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
    )
    return parser.parse_args()


def fundamental_from_calibration(
    left_k: np.ndarray,
    right_k: np.ndarray,
    transform_meters: np.ndarray,
) -> np.ndarray:
    rotation = transform_meters[:3, :3]
    translation = transform_meters[:3, 3]
    skew = np.array(
        [
            [0.0, -translation[2], translation[1]],
            [translation[2], 0.0, -translation[0]],
            [-translation[1], translation[0], 0.0],
        ],
        dtype=np.float64,
    )
    essential = skew @ rotation
    return (
        np.linalg.inv(right_k).T
        @ essential
        @ np.linalg.inv(left_k)
    )


def match_sift_with_margins(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    max_features: int,
    ratio: float,
) -> dict[str, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints_left, descriptors_left = sift.detectAndCompute(
        left_gray,
        None,
    )
    keypoints_right, descriptors_right = sift.detectAndCompute(
        right_gray,
        None,
    )
    if (
        descriptors_left is None
        or descriptors_right is None
        or len(keypoints_left) < 20
        or len(keypoints_right) < 20
    ):
        return {
            "points_left": np.empty((0, 2)),
            "points_right": np.empty((0, 2)),
            "forward_ratio": np.empty((0,)),
            "backward_ratio": np.empty((0,)),
            "match_distance": np.empty((0,)),
        }
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(descriptors_left, descriptors_right, k=2)
    backward = matcher.knnMatch(descriptors_right, descriptors_left, k=2)
    reverse_best: dict[int, tuple[int, float]] = {}
    for pair in backward:
        if len(pair) < 2:
            continue
        best, second = pair
        reverse_ratio = float(
            best.distance / max(second.distance, 1e-8)
        )
        reverse_best[best.queryIdx] = (
            best.trainIdx,
            reverse_ratio,
        )
    selected_left = []
    selected_right = []
    selected_forward_ratio = []
    selected_backward_ratio = []
    selected_distance = []
    for pair in forward:
        if len(pair) < 2:
            continue
        best, second = pair
        forward_ratio = float(
            best.distance / max(second.distance, 1e-8)
        )
        if forward_ratio >= ratio:
            continue
        reverse = reverse_best.get(best.trainIdx)
        if reverse is None or reverse[0] != best.queryIdx:
            continue
        if reverse[1] >= ratio:
            continue
        selected_left.append(keypoints_left[best.queryIdx].pt)
        selected_right.append(keypoints_right[best.trainIdx].pt)
        selected_forward_ratio.append(forward_ratio)
        selected_backward_ratio.append(reverse[1])
        selected_distance.append(float(best.distance))
    return {
        "points_left": np.asarray(selected_left, dtype=np.float64),
        "points_right": np.asarray(selected_right, dtype=np.float64),
        "forward_ratio": np.asarray(
            selected_forward_ratio,
            dtype=np.float64,
        ),
        "backward_ratio": np.asarray(
            selected_backward_ratio,
            dtype=np.float64,
        ),
        "match_distance": np.asarray(
            selected_distance,
            dtype=np.float64,
        ),
    }


def triangulation_residuals(
    points_left: np.ndarray,
    points_right: np.ndarray,
    left_k: np.ndarray,
    right_k: np.ndarray,
    transform_meters: np.ndarray,
) -> dict[str, np.ndarray]:
    rotation = transform_meters[:3, :3]
    translation = transform_meters[:3, 3]
    p_left = left_k @ np.c_[np.eye(3), np.zeros(3)]
    p_right = right_k @ np.c_[rotation, translation]
    homogeneous = cv2.triangulatePoints(
        p_left,
        p_right,
        points_left.T,
        points_right.T,
    )
    points = (homogeneous[:3] / homogeneous[3:4]).T
    points_right_camera = points @ rotation.T + translation
    projected_left = points @ left_k.T
    projected_right = points_right_camera @ right_k.T
    projected_left = (
        projected_left[:, :2]
        / projected_left[:, 2:3].clip(1e-8)
    )
    projected_right = (
        projected_right[:, :2]
        / projected_right[:, 2:3].clip(1e-8)
    )
    error_left = np.linalg.norm(
        projected_left - points_left,
        axis=1,
    )
    error_right = np.linalg.norm(
        projected_right - points_right,
        axis=1,
    )
    depth_left = points[:, 2]
    depth_right = points_right_camera[:, 2]
    valid = (
        np.isfinite(depth_left)
        & np.isfinite(depth_right)
        & (depth_left > 0)
        & (depth_right > 0)
    )
    return {
        "depth_left": depth_left,
        "depth_right": depth_right,
        "error_left": error_left,
        "error_right": error_right,
        "valid": valid,
    }


def binary_boundary_mask(gt: np.ndarray) -> np.ndarray:
    valid = np.isfinite(gt) & (gt > 0)
    log_depth = np.log(np.maximum(gt, 1e-6)).astype(np.float32)
    gx = cv2.Sobel(log_depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_depth, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)
    if not valid.any():
        return np.zeros_like(valid)
    threshold = float(np.quantile(gradient[valid], 0.90))
    return valid & (gradient >= threshold)


def summarize_filter(
    mask: np.ndarray,
    truth_mask: np.ndarray,
    abs_log_error: np.ndarray,
) -> dict:
    selected = mask & truth_mask
    count = int(selected.sum())
    result = {
        "matches": int(mask.sum()),
        "gt_valid_matches": count,
        "median_abs_log_error": None,
        "fraction_within_10pct": None,
        "fraction_within_20pct": None,
    }
    if count:
        errors = abs_log_error[mask & truth_mask]
        errors = errors[np.isfinite(errors)]
        if errors.size:
            result["median_abs_log_error"] = float(
                np.median(errors)
            )
            result["fraction_within_10pct"] = float(
                np.mean(errors <= np.log(1.10))
            )
            result["fraction_within_20pct"] = float(
                np.mean(errors <= np.log(1.20))
            )
    return result


def evaluate_mode(
    left_image: np.ndarray,
    right_image: np.ndarray,
    gt_depth: np.ndarray,
    left_k: np.ndarray,
    right_k: np.ndarray,
    transform_meters: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    matches = match_sift_with_margins(
        to_gray_uint8(left_image),
        to_gray_uint8(right_image),
        args.max_features,
        args.ratio,
    )
    points_left = matches["points_left"]
    points_right = matches["points_right"]
    count = len(points_left)
    if count == 0:
        return {"matches": 0}
    fundamental = fundamental_from_calibration(
        left_k,
        right_k,
        transform_meters,
    )
    sampson = epipolar_distance(
        fundamental,
        points_left,
        points_right,
    )
    residuals = triangulation_residuals(
        points_left,
        points_right,
        left_k,
        right_k,
        transform_meters,
    )
    error_left = residuals["error_left"]
    error_right = residuals["error_right"]
    depth = residuals["depth_left"]
    valid_geometry = residuals["valid"]

    x = np.clip(
        np.round(points_left[:, 0]).astype(int),
        0,
        gt_depth.shape[1] - 1,
    )
    y = np.clip(
        np.round(points_left[:, 1]).astype(int),
        0,
        gt_depth.shape[0] - 1,
    )
    gt_value = gt_depth[y, x].astype(np.float64)
    boundary_truth = binary_boundary_mask(gt_depth)[y, x]
    truth_mask = (
        valid_geometry
        & np.isfinite(gt_value)
        & (gt_value > 0)
        & (depth > 0)
        & (depth >= 0.5)
        & (depth <= 12.0)
    )
    abs_log_error = np.full(count, np.nan, dtype=np.float64)
    abs_log_error[truth_mask] = np.abs(
        np.log(depth[truth_mask] / gt_value[truth_mask])
    )
    boundary_valid = truth_mask & boundary_truth

    filters = {
        "mutual_ratio": np.ones(count, dtype=bool),
        "sampson": sampson <= args.sampson_px,
        "reprojection_both": (
            (error_left <= args.reprojection_px)
            & (error_right <= args.reprojection_px)
        ),
        "combined": (
            (sampson <= args.sampson_px)
            & (error_left <= args.reprojection_px)
            & (error_right <= args.reprojection_px)
        ),
        "strict_combined": (
            (sampson <= args.strict_px)
            & (error_left <= args.strict_px)
            & (error_right <= args.strict_px)
        ),
    }
    filter_summaries = {
        name: summarize_filter(mask, truth_mask, abs_log_error)
        for name, mask in filters.items()
    }
    boundary_retention = {}
    for name, mask in filters.items():
        baseline_count = int(boundary_valid.sum())
        retained = int((boundary_valid & mask).sum())
        boundary_retention[name] = {
            "gt_boundary_matches": baseline_count,
            "retained": retained,
            "retention": (
                float(retained / baseline_count)
                if baseline_count
                else None
            ),
        }

    soft_geo = np.exp(
        -np.maximum(
            sampson,
            np.maximum(error_left, error_right),
        )
        / max(args.strict_px, 1e-6)
    )
    return {
        "matches": count,
        "sampson_px": {
            "median": float(np.median(sampson)),
            "p75": float(np.quantile(sampson, 0.75)),
            "p90": float(np.quantile(sampson, 0.90)),
        },
        "left_reprojection_px": {
            "median": float(np.median(error_left)),
            "p75": float(np.quantile(error_left, 0.75)),
            "p90": float(np.quantile(error_left, 0.90)),
        },
        "right_reprojection_px": {
            "median": float(np.median(error_right)),
            "p75": float(np.quantile(error_right, 0.75)),
            "p90": float(np.quantile(error_right, 0.90)),
        },
        "filters": filter_summaries,
        "boundary_retention": boundary_retention,
        "soft_weight_sum": float(soft_geo.sum()),
        "soft_weight_mean": float(soft_geo.mean()),
    }


def aggregate_mode(rows: list[dict]) -> dict:
    if not rows:
        return {}
    filter_names = list(rows[0]["filters"].keys())
    summary: dict = {
        "frames": len(rows),
        "matches": int(sum(row["matches"] for row in rows)),
        "filters": {},
    }
    for name in filter_names:
        selected = sum(
            row["filters"][name]["matches"] for row in rows
        )
        gt_valid = sum(
            row["filters"][name]["gt_valid_matches"]
            for row in rows
        )
        summary["filters"][name] = {
            "matches": int(selected),
            "retention": float(
                selected
                / max(sum(row["matches"] for row in rows), 1)
            ),
            "gt_valid_matches": int(gt_valid),
            "fraction_within_10pct": float(
                np.mean(
                    [
                        row["filters"][name][
                            "fraction_within_10pct"
                        ]
                        for row in rows
                        if row["filters"][name][
                            "fraction_within_10pct"
                        ]
                        is not None
                    ]
                )
            )
            if any(
                row["filters"][name][
                    "fraction_within_10pct"
                ]
                is not None
                for row in rows
            )
            else None,
            "fraction_within_20pct": float(
                np.mean(
                    [
                        row["filters"][name][
                            "fraction_within_20pct"
                        ]
                        for row in rows
                        if row["filters"][name][
                            "fraction_within_20pct"
                        ]
                        is not None
                    ]
                )
            )
            if any(
                row["filters"][name][
                    "fraction_within_20pct"
                ]
                is not None
                for row in rows
            )
            else None,
            "gt_boundary_matches": int(
                sum(
                    row["boundary_retention"][name][
                        "gt_boundary_matches"
                    ]
                    for row in rows
                )
            ),
            "boundary_retained": int(
                sum(
                    row["boundary_retention"][name]["retained"]
                    for row in rows
                )
            ),
        }
        boundary_total = summary["filters"][name][
            "gt_boundary_matches"
        ]
        summary["filters"][name]["boundary_retention"] = (
            float(
                summary["filters"][name]["boundary_retained"]
                / boundary_total
            )
            if boundary_total
            else None
        )
    summary["mean_sampson_px_median"] = float(
        np.mean([row["sampson_px"]["median"] for row in rows])
    )
    summary["mean_left_reprojection_px_median"] = float(
        np.mean(
            [row["left_reprojection_px"]["median"] for row in rows]
        )
    )
    summary["mean_right_reprojection_px_median"] = float(
        np.mean(
            [row["right_reprojection_px"]["median"] for row in rows]
        )
    )
    summary["mean_soft_weight"] = float(
        np.mean([row["soft_weight_mean"] for row in rows])
    )
    return summary


def main() -> int:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    left_k = calibration.left_k.copy()
    right_k = calibration.right_k.copy()
    left_k[0, :] *= args.width / calibration.width
    left_k[1, :] *= args.height / calibration.height
    right_k[0, :] *= args.width / calibration.width
    right_k[1, :] *= args.height / calibration.height
    transform = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float64,
    ).copy()
    transform[:3, 3] /= 1000.0

    mode_rows: dict[str, list[dict]] = {
        "resize_then_undistort_raw": [],
        "undistort_then_resize_raw": [],
        "undistort_then_resize_normalized": [],
    }
    raw_rows = []
    for fold in args.folds:
        manifest = (
            args.project_root
            / "manifests_protocols/folds"
            / f"fold{fold}/train_triplets.jsonl"
        )
        records = evenly_spaced_rows(
            unique_target_records(read_jsonl(manifest)),
            args.frames_per_fold,
        )
        for record in records:
            image_key = str(record.get("image", record.get("target_image")))
            left_path = args.root / image_key
            right_path = raw_right_path(args.root, image_key)
            if not right_path.exists():
                continue
            left_raw, left_meta = read_raw_rgb(left_path)
            right_raw, right_meta = read_raw_rgb(right_path)
            if (
                left_raw.shape != right_raw.shape
                or left_raw.ndim != 3
                or left_raw.shape[2] != 3
            ):
                raise ValueError(
                    f"left/right shape mismatch: {image_key} "
                    f"{left_raw.shape} vs {right_raw.shape}"
                )
            source_height, source_width = left_raw.shape[:2]
            left_stats = image_statistics(left_raw)
            right_stats = image_statistics(right_raw)
            raw_rows.append(
                {
                    "fold": fold,
                    "image": image_key,
                    "right_image": str(
                        right_path.relative_to(args.root)
                    ),
                    "left_metadata": left_meta,
                    "right_metadata": right_meta,
                    "left_stats": left_stats,
                    "right_stats": right_stats,
                    "mean_rgb_abs_diff": float(
                        np.mean(
                            np.abs(
                                np.asarray(left_stats["mean_rgb"])
                                - np.asarray(right_stats["mean_rgb"])
                            )
                        )
                    ),
                }
            )
            left_resize_undistort = resize_then_undistort(
                left_raw,
                calibration.left_k,
                calibration.left_dist,
                source_width,
                source_height,
                args.width,
                args.height,
            )
            right_resize_undistort = resize_then_undistort(
                right_raw,
                calibration.right_k,
                calibration.right_dist,
                source_width,
                source_height,
                args.width,
                args.height,
            )
            left_undistort_resize = undistort_then_resize(
                left_raw,
                calibration.left_k,
                calibration.left_dist,
                args.width,
                args.height,
            )
            right_undistort_resize = undistort_then_resize(
                right_raw,
                calibration.right_k,
                calibration.right_dist,
                args.width,
                args.height,
            )
            left_normalized = normalize_independently(
                left_undistort_resize
            )
            right_normalized = normalize_independently(
                right_undistort_resize
            )
            depth_path = (
                args.root / record["depth"]
                if "depth" in record
                else args.root / record["target_depth"]
            )
            depth_raw = tifffile.imread(str(depth_path)).astype(
                np.float32
            )
            gt_depth = prepare_depth_like_image(
                depth_raw,
                calibration.left_k,
                calibration.left_dist,
                source_width,
                source_height,
                args.width,
                args.height,
            )
            mode_images = {
                "resize_then_undistort_raw": (
                    left_resize_undistort,
                    right_resize_undistort,
                ),
                "undistort_then_resize_raw": (
                    left_undistort_resize,
                    right_undistort_resize,
                ),
                "undistort_then_resize_normalized": (
                    left_normalized,
                    right_normalized,
                ),
            }
            for mode, (left_image, right_image) in mode_images.items():
                result = evaluate_mode(
                    left_image,
                    right_image,
                    gt_depth,
                    left_k,
                    right_k,
                    transform,
                    args,
                )
                mode_rows[mode].append(
                    {
                        "fold": fold,
                        "image": image_key,
                        **result,
                    }
                )

    result = {
        "protocol": {
            "purpose": (
                "zero-training raw left/right preprocessing and calibrated "
                "pair-filter audit; GT used only for diagnostics"
            ),
            "folds": args.folds,
            "frames_per_fold": args.frames_per_fold,
            "target_size": [args.width, args.height],
            "max_features": args.max_features,
            "ratio": args.ratio,
            "sampson_px": args.sampson_px,
            "reprojection_px": args.reprojection_px,
            "strict_px": args.strict_px,
        },
        "raw_image_pairs": len(raw_rows),
        "raw_summary": {
            "left_dtype": sorted(
                {
                    row["left_metadata"]["original_dtype"]
                    for row in raw_rows
                }
            ),
            "right_dtype": sorted(
                {
                    row["right_metadata"]["original_dtype"]
                    for row in raw_rows
                }
            ),
            "left_shape": sorted(
                {
                    tuple(row["left_metadata"]["original_shape"])
                    for row in raw_rows
                }
            ),
            "right_shape": sorted(
                {
                    tuple(row["right_metadata"]["original_shape"])
                    for row in raw_rows
                }
            ),
            "mean_rgb_abs_diff": float(
                np.mean(
                    [
                        row["mean_rgb_abs_diff"]
                        for row in raw_rows
                    ]
                )
            )
            if raw_rows
            else None,
        },
        "modes": {
            name: aggregate_mode(rows)
            for name, rows in mode_rows.items()
        },
        "raw_rows": raw_rows,
        "frame_rows": mode_rows,
    }
    args.out.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["raw_summary"], indent=2))
    print(json.dumps(result["modes"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
