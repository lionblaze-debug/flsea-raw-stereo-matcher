from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import (
    epipolar_distance,
    safe_spearman,
)
from arc_depth.raw_stereo import (
    normalize_independently,
    raw_right_path,
    read_raw_rgb,
    to_gray_uint8,
    undistort_then_resize,
    undistort_then_resize_depth,
)
from audit_raw_stereo_pairing import (
    fundamental_from_calibration,
    match_sift_with_margins,
    triangulation_residuals,
)
from audit_stereo_visibility_boundary import scaled_camera_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build RGT trackable stereo hint cache and audit against RGT GT"
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--left-hint-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-temporal-features", type=int, default=5000)
    parser.add_argument("--temporal-ratio", type=float, default=0.80)
    parser.add_argument("--max-stereo-features", type=int, default=4000)
    parser.add_argument("--stereo-ratio", type=float, default=0.75)
    parser.add_argument("--sampson-px", type=float, default=1.5)
    parser.add_argument("--reprojection-px", type=float, default=1.5)
    parser.add_argument("--soft-filter-scale", type=float, default=0.75)
    parser.add_argument("--min-depth", type=float, default=0.5)
    parser.add_argument("--max-depth", type=float, default=12.0)
    parser.add_argument("--min-stereo-points", type=int, default=12)
    parser.add_argument("--max-stereo-points", type=int, default=256)
    parser.add_argument("--max-hint-points", type=int, default=512)
    parser.add_argument("--radius-px", type=float, default=12.0)
    parser.add_argument("--color-tau", type=float, default=0.08)
    parser.add_argument("--color-max", type=float, default=0.12)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def load_manifest_sources(fold_root: Path) -> dict[str, list[str]]:
    unique: dict[str, dict] = {}
    for fold in range(4):
        path = fold_root / f"fold{fold}" / "train_triplets.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            unique.setdefault(str(record["target_image"]), record)
    return {
        target: [str(item) for item in record.get("source_images", [])]
        for target, record in unique.items()
    }


def right_depth_path(root: Path, left_relative: str) -> Path:
    right = raw_right_path(root, left_relative)
    relative = right.relative_to(root).as_posix()
    relative = relative.replace("/imgs/RGT/", "/depth/RGT/")
    return root / Path(relative).with_name(
        Path(relative).stem + "_abs_depth.tif"
    )


def match_temporal_features(
    first: np.ndarray,
    second: np.ndarray,
    max_features: int,
    ratio: float,
) -> np.ndarray:
    sift = cv2.SIFT_create(nfeatures=max_features)
    kp_first, desc_first = sift.detectAndCompute(first, None)
    kp_second, desc_second = sift.detectAndCompute(second, None)
    if (
        desc_first is None
        or desc_second is None
        or len(kp_first) < 20
        or len(kp_second) < 20
    ):
        return np.empty((0, 2), dtype=np.float64)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(desc_first, desc_second, k=2)
    backward = matcher.knnMatch(desc_second, desc_first, k=2)
    reverse: dict[int, int] = {}
    for pair in backward:
        if len(pair) < 2:
            continue
        best, next_best = pair
        if best.distance < ratio * next_best.distance:
            reverse[best.queryIdx] = best.trainIdx
    selected = []
    for pair in forward:
        if len(pair) < 2:
            continue
        best, next_best = pair
        if best.distance >= ratio * next_best.distance:
            continue
        if reverse.get(best.trainIdx) != best.queryIdx:
            continue
        selected.append(best)
    if len(selected) < 12:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(
        [kp_first[item.queryIdx].pt for item in selected],
        dtype=np.float64,
    )


def stereo_right_anchors(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    left_k: np.ndarray,
    right_k: np.ndarray,
    transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left_norm = normalize_independently(left_rgb)
    right_norm = normalize_independently(right_rgb)
    matches = match_sift_with_margins(
        to_gray_uint8(left_norm),
        to_gray_uint8(right_norm),
        args.max_stereo_features,
        args.stereo_ratio,
    )
    points_left = matches["points_left"]
    points_right = matches["points_right"]
    if len(points_left) < args.min_stereo_points:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    fundamental = fundamental_from_calibration(
        left_k,
        right_k,
        transform,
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
        transform,
    )
    hard_valid = (
        residuals["valid"]
        & (residuals["depth_left"] >= args.min_depth)
        & (residuals["depth_left"] <= args.max_depth)
        & (residuals["depth_right"] >= args.min_depth)
        & (residuals["depth_right"] <= args.max_depth)
        & (sampson <= args.sampson_px)
        & (residuals["error_left"] <= args.reprojection_px)
        & (residuals["error_right"] <= args.reprojection_px)
    )
    if int(hard_valid.sum()) < args.min_stereo_points:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    geometry_error = np.maximum(
        sampson[hard_valid],
        np.maximum(
            residuals["error_left"][hard_valid],
            residuals["error_right"][hard_valid],
        ),
    )
    confidence = np.clip(
        np.exp(
            -geometry_error / max(args.soft_filter_scale, 1e-6)
        ),
        0.05,
        1.0,
    )
    points = points_right[hard_valid]
    depth = residuals["depth_right"][hard_valid]
    if len(points) > args.max_stereo_points:
        selected = np.argsort(confidence)[-args.max_stereo_points :]
        points = points[selected]
        depth = depth[selected]
        confidence = confidence[selected]
    return (
        points.astype(np.float32),
        depth.astype(np.float32),
        confidence.astype(np.float32),
    )


def propagate_depth_to_points(
    points: np.ndarray,
    anchor_points: np.ndarray,
    anchor_depth: np.ndarray,
    anchor_confidence: np.ndarray,
    image_rgb: np.ndarray,
    radius: float,
    color_tau: float,
    color_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0 or len(anchor_points) == 0:
        return (
            np.zeros((len(points),), dtype=np.float32),
            np.zeros((len(points),), dtype=np.float32),
        )
    tree = cKDTree(anchor_points.astype(np.float64))
    k = min(8, len(anchor_points))
    distances, indices = tree.query(points.astype(np.float64), k=k)
    if distances.ndim == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    local_depth = 1.0 / np.maximum(
        anchor_depth[indices].astype(np.float64),
        1e-6,
    )
    local_confidence = anchor_confidence[indices].astype(np.float64)
    anchor_rgb = image_rgb[
        np.round(anchor_points[:, 1]).astype(int).clip(
            0, image_rgb.shape[0] - 1
        ),
        np.round(anchor_points[:, 0]).astype(int).clip(
            0, image_rgb.shape[1] - 1
        ),
    ].astype(np.float64)
    local_rgb = anchor_rgb[indices]
    px = np.round(points[:, 1]).astype(int).clip(
        0, image_rgb.shape[0] - 1
    )
    py = np.round(points[:, 0]).astype(int).clip(
        0, image_rgb.shape[1] - 1
    )
    pixel_rgb = image_rgb[px, py].astype(np.float64)[:, None, :]
    color_error = np.mean(np.abs(local_rgb - pixel_rgb), axis=2)
    keep = (
        (distances <= radius)
        & (color_error <= color_max)
        & np.isfinite(local_depth)
    )
    weights = (
        local_confidence
        * np.exp(-distances / max(radius, 1e-6))
        * np.exp(-color_error / max(color_tau, 1e-6))
        * keep
    )
    weight_sum = weights.sum(axis=1)
    has_support = (
        weight_sum > 1e-8
    ) & np.any(keep, axis=1)
    predicted_inverse = (
        (weights * np.where(keep, local_depth, 0.0)).sum(axis=1)
        / np.maximum(weight_sum, 1e-8)
    )
    predicted_depth = 1.0 / np.maximum(predicted_inverse, 1e-6)
    confidence_ratio = weight_sum / np.maximum(
        (local_confidence * keep).sum(axis=1),
        1e-8,
    )
    predicted_confidence = (
        weights.max(axis=1) * confidence_ratio
    ).clip(0.0, 1.0)
    predicted_depth[~has_support] = 0.0
    predicted_confidence[~has_support] = 0.0
    return (
        predicted_depth.astype(np.float32),
        predicted_confidence.astype(np.float32),
    )


def robust_affine_abs_rel(
    predicted: np.ndarray,
    target: np.ndarray,
) -> float:
    x = np.log(np.maximum(predicted, 1e-8))
    y = np.log(np.maximum(target, 1e-8))
    design = np.stack([x, np.ones_like(x)], axis=1)
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = np.exp(design @ solution)
    return float(np.mean(np.abs(fitted - target) / target))


def build_one(task: tuple[str, list[str], str, str, str, str, int, int, dict]) -> dict:
    (
        target_image,
        source_images,
        root_text,
        left_hint_text,
        out_text,
        calibration_text,
        height,
        width,
        params,
    ) = task
    root = Path(root_text)
    left_hint_root = Path(left_hint_text)
    out_root = Path(out_text)
    calibration = load_flsea_calibration(Path(calibration_text))
    left_k = scaled_camera_matrix(
        calibration.left_k,
        calibration.width,
        calibration.height,
        width,
        height,
    )
    right_k = scaled_camera_matrix(
        calibration.right_k,
        calibration.width,
        calibration.height,
        width,
        height,
    )
    transform = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float32,
    ).copy()
    transform[:3, 3] /= 1000.0
    transform = transform.astype(np.float64)

    left_relative = target_image
    right_path = raw_right_path(root, left_relative)
    if not right_path.exists():
        return {"status": "missing_right"}
    right_relative = right_path.relative_to(root)
    left_key = Path(left_relative).with_suffix(".npz")
    left_hint_path = left_hint_root / left_key
    if not left_hint_path.exists():
        return {"status": "missing_left_hint"}
    with np.load(left_hint_path) as left_data:
        left_weight = np.asarray(
            left_data["track_weight_map"],
            dtype=np.float32,
        )
        left_depth = np.asarray(
            left_data["track_depth_map"],
            dtype=np.float32,
        )
    left_count = int(
        (
            np.isfinite(left_depth)
            & (left_depth > 0)
            & np.isfinite(left_weight)
            & (left_weight > 0)
        ).sum()
    )
    budget = min(left_count, int(params["max_hint_points"]))
    if budget <= 0:
        return {"status": "empty_left_hint"}

    left_raw, _ = read_raw_rgb(root / left_relative)
    right_raw, _ = read_raw_rgb(right_path)
    left_rgb = undistort_then_resize(
        left_raw,
        calibration.left_k,
        calibration.left_dist,
        width,
        height,
    )
    right_rgb = undistort_then_resize(
        right_raw,
        calibration.right_k,
        calibration.right_dist,
        width,
        height,
    )
    anchor_points, anchor_depth, anchor_confidence = stereo_right_anchors(
        left_rgb,
        right_rgb,
        left_k,
        right_k,
        transform,
        argparse.Namespace(**params),
    )
    if len(anchor_points) < int(params["min_stereo_points"]):
        return {"status": "too_few_right_anchors"}

    target_gray = to_gray_uint8(right_rgb)
    candidates: dict[tuple[int, int], tuple[float, float]] = {}
    raw_candidate_total = 0
    propagated_total = 0
    for source_left in source_images:
        source_path = raw_right_path(root, source_left)
        if not source_path.exists():
            continue
        source_raw, _ = read_raw_rgb(source_path)
        source_rgb = undistort_then_resize(
            source_raw,
            calibration.right_k,
            calibration.right_dist,
            width,
            height,
        )
        points = match_temporal_features(
            target_gray,
            to_gray_uint8(source_rgb),
            int(params["max_temporal_features"]),
            float(params["temporal_ratio"]),
        )
        raw_candidate_total += int(len(points))
        if len(points) == 0:
            continue
        depth, confidence = propagate_depth_to_points(
            points,
            anchor_points,
            anchor_depth,
            anchor_confidence,
            right_rgb,
            float(params["radius_px"]),
            float(params["color_tau"]),
            float(params["color_max"]),
        )
        valid = (
            np.isfinite(depth)
            & np.isfinite(confidence)
            & (depth > 0)
            & (confidence > 0)
        )
        propagated_total += int(valid.sum())
        x = np.round(points[:, 0]).astype(int).clip(0, width - 1)
        y = np.round(points[:, 1]).astype(int).clip(0, height - 1)
        for px, py, pz, pc in zip(
            x[valid],
            y[valid],
            depth[valid],
            confidence[valid],
        ):
            key = (int(py), int(px))
            previous = candidates.get(key)
            if previous is None or float(pc) > previous[0]:
                candidates[key] = (float(pc), float(pz))
    items = sorted(candidates.items())
    candidate_count = len(items)
    deficit = max(budget - candidate_count, 0)
    if candidate_count > budget:
        digest = hashlib.sha256(
            right_relative.as_posix().encode("utf-8")
        ).digest()
        indices = np.random.default_rng(
            int.from_bytes(digest[:8], "little")
        ).choice(
            candidate_count,
            size=budget,
            replace=False,
        )
        selected = [items[int(index)] for index in indices]
    else:
        selected = items

    hint_depth = np.zeros((height, width), dtype=np.float32)
    hint_weight = np.zeros((height, width), dtype=np.float32)
    for (py, px), (_, depth_value) in selected:
        hint_depth[py, px] = float(depth_value)
        hint_weight[py, px] = 1.0
    output_path = out_root / right_relative.with_suffix(".npz")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            track_depth_map=hint_depth,
            track_weight_map=hint_weight,
            height=np.asarray(height, dtype=np.int32),
            width=np.asarray(width, dtype=np.int32),
            right_image=np.asarray(right_relative.as_posix()),
            left_image=np.asarray(left_relative),
            pairs=np.asarray(
                json.dumps(
                    {
                        "mode": "right_trackable_stereo_hints",
                        "source_images": source_images,
                    }
                )
            ),
            hint_mode=np.asarray("right_trackable_stereo_hints"),
            hint_target_count=np.asarray(budget, dtype=np.int32),
            hint_candidate_count=np.asarray(
                candidate_count,
                dtype=np.int32,
            ),
            hint_left_reference_count=np.asarray(
                left_count,
                dtype=np.int32,
            ),
            hint_deficit_count=np.asarray(
                deficit,
                dtype=np.int32,
            ),
        )
    temporary.replace(output_path)

    gt_path = right_depth_path(root, left_relative)
    audit = {
        "status": "saved",
        "scene": right_relative.parts[0],
        "right_image": right_relative.as_posix(),
        "left_reference_count": left_count,
        "target_budget": budget,
        "candidate_count": candidate_count,
        "raw_candidate_total": raw_candidate_total,
        "propagated_total": propagated_total,
        "saved_count": int((hint_weight > 0).sum()),
        "deficit": deficit,
        "anchor_count": int(len(anchor_points)),
    }
    if not gt_path.exists():
        audit["audit_error"] = "missing_gt"
        return audit
    gt_raw = tifffile.imread(str(gt_path)).astype(np.float32)
    gt = undistort_then_resize_depth(
        gt_raw,
        calibration.right_k,
        calibration.right_dist,
        width,
        height,
    )
    ys, xs = np.nonzero(hint_weight > 0)
    predicted = hint_depth[ys, xs].astype(np.float64)
    target = gt[ys, xs].astype(np.float64)
    valid = (
        np.isfinite(predicted)
        & np.isfinite(target)
        & (predicted > 0)
        & (target > 0)
    )
    if int(valid.sum()) < 8:
        audit["audit_error"] = "too_few_gt_points"
        return audit
    predicted = predicted[valid]
    target = target[valid]
    audit.update(
        {
            "audit_points": int(len(predicted)),
            "depth_spearman": safe_spearman(predicted, target),
            "affine_abs_rel": robust_affine_abs_rel(
                predicted,
                target,
            ),
            "depth_ratio_median": float(
                np.median(predicted / target)
            ),
        }
    )
    return audit


def percentile(
    values: list[float],
    name: str,
) -> dict[str, float | int | None]:
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"name": name, "count": 0}
    q = np.percentile(values, [0, 10, 25, 50, 75, 90, 95, 99, 100])
    return {
        "count": len(values),
        "min": float(q[0]),
        "p10": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p90": float(q[5]),
        "p95": float(q[6]),
        "p99": float(q[7]),
        "max": float(q[8]),
    }


def main() -> int:
    args = parse_args()
    source_map = load_manifest_sources(args.fold_root)
    target_filter = {
        str(json.loads(line)["target_image"])
        for line in args.target_manifest.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    }
    params = {
        "max_temporal_features": args.max_temporal_features,
        "temporal_ratio": args.temporal_ratio,
        "max_stereo_features": args.max_stereo_features,
        "stereo_ratio": args.stereo_ratio,
        "sampson_px": args.sampson_px,
        "reprojection_px": args.reprojection_px,
        "soft_filter_scale": args.soft_filter_scale,
        "min_depth": args.min_depth,
        "max_depth": args.max_depth,
        "min_stereo_points": args.min_stereo_points,
        "max_stereo_points": args.max_stereo_points,
        "max_hint_points": args.max_hint_points,
        "radius_px": args.radius_px,
        "color_tau": args.color_tau,
        "color_max": args.color_max,
    }
    calibration_text = (
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    tasks = [
        (
            target,
            source_map[target],
            str(args.root),
            str(args.left_hint_root),
            str(args.out),
            str(calibration_text),
            args.height,
            args.width,
            params,
        )
        for target in sorted(target_filter)
        if target in source_map
    ]
    rows = []
    if args.workers <= 1:
        for index, row in enumerate(map(build_one, tasks)):
            rows.append(row)
            if (index + 1) % 100 == 0:
                print(
                    json.dumps(
                        {"processed": index + 1, "total": len(tasks)}
                    ),
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            for index, row in enumerate(
                executor.map(build_one, tasks, chunksize=2)
            ):
                rows.append(row)
                if (index + 1) % 100 == 0:
                    print(
                        json.dumps(
                            {
                                "processed": index + 1,
                                "total": len(tasks),
                            }
                        ),
                        flush=True,
                    )
    saved = [row for row in rows if row.get("status") == "saved"]
    audited = [
        row for row in saved if row.get("depth_spearman") is not None
    ]
    summary = {
        "mode": "right_trackable_stereo_hints",
        "tasks": len(tasks),
        "saved": len(saved),
        "audited": len(audited),
        "status_counts": {
            status: sum(row.get("status") == status for row in rows)
            for status in sorted(
                {str(row.get("status")) for row in rows}
            )
        },
        "deficit_frames": sum(
            int(row.get("deficit", 0) > 0) for row in saved
        ),
        "distributions": {
            name: percentile(
                [row[key] for row in saved if key in row],
                name,
            )
            for name, key in (
                ("left_reference_count", "left_reference_count"),
                ("target_budget", "target_budget"),
                ("candidate_count", "candidate_count"),
                ("saved_count", "saved_count"),
                ("anchor_count", "anchor_count"),
                ("depth_spearman", "depth_spearman"),
                ("affine_abs_rel", "affine_abs_rel"),
                ("depth_ratio_median", "depth_ratio_median"),
            )
        },
        "audit_gate": {
            "spearman_median": percentile(
                [
                    row["depth_spearman"]
                    for row in audited
                    if row.get("depth_spearman") is not None
                ],
                "depth_spearman",
            ).get("median"),
            "affine_abs_rel_median": percentile(
                [row["affine_abs_rel"] for row in audited],
                "affine_abs_rel",
            ).get("median"),
            "spearman_target": 0.80,
            "affine_abs_rel_limit": 0.15,
        },
        "rows": rows,
    }
    gate = summary["audit_gate"]
    gate["pass"] = bool(
        gate["spearman_median"] is not None
        and gate["spearman_median"] >= gate["spearman_target"]
        and gate["affine_abs_rel_median"] is not None
        and gate["affine_abs_rel_median"]
        <= gate["affine_abs_rel_limit"]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "tasks": summary["tasks"],
                "saved": summary["saved"],
                "audited": summary["audited"],
                "deficit_frames": summary["deficit_frames"],
                "audit_gate": summary["audit_gate"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
