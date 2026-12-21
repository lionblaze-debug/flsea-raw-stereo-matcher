from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.p1_data import load_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit fixed multi-scale matching along epipolar lines"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--max-points", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--refine-levels", type=int, default=3)
    parser.add_argument("--max-features", type=int, default=5000)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def right_path(root: Path, left_relative: str) -> Path:
    relative = left_relative.replace("/imgs/LFT/", "/imgs/RGT/")
    path = Path(relative)
    name = path.name
    if name.startswith("LFT_"):
        name = "RGT_" + name[len("LFT_") :]
    return root / path.with_name(name)


def gray_tensor(rgb, height: int, width: int) -> np.ndarray:
    image = rgb.numpy().transpose(1, 2, 0)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(
        (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )


def mutual_sift_matches(
    left: np.ndarray,
    right: np.ndarray,
    max_features: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    sift = cv2.SIFT_create(nfeatures=max_features)
    kp_left, desc_left = sift.detectAndCompute(left, None)
    kp_right, desc_right = sift.detectAndCompute(right, None)
    if desc_left is None or desc_right is None:
        return np.empty((0, 2)), np.empty((0, 2)), None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(desc_left, desc_right, k=2)
    backward = matcher.knnMatch(desc_right, desc_left, k=2)
    reverse = {}
    for pair in backward:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < 0.75 * second.distance:
            reverse[best.queryIdx] = best.trainIdx
    selected = []
    for pair in forward:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance >= 0.75 * second.distance:
            continue
        if reverse.get(best.trainIdx) != best.queryIdx:
            continue
        selected.append(best)
    if len(selected) < 20:
        return np.empty((0, 2)), np.empty((0, 2)), None
    points_left = np.asarray(
        [kp_left[item.queryIdx].pt for item in selected],
        dtype=np.float64,
    )
    points_right = np.asarray(
        [kp_right[item.trainIdx].pt for item in selected],
        dtype=np.float64,
    )
    return points_left, points_right, None


def estimate_fundamental(
    points_left: np.ndarray,
    points_right: np.ndarray,
    left_k: np.ndarray,
    right_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    homogeneous_left = np.concatenate(
        [points_left, np.ones((len(points_left), 1))],
        axis=1,
    )
    homogeneous_right = np.concatenate(
        [points_right, np.ones((len(points_right), 1))],
        axis=1,
    )
    normalized_left = homogeneous_left @ np.linalg.inv(left_k).T
    normalized_right = homogeneous_right @ np.linalg.inv(right_k).T
    normalized_left = normalized_left[:, :2] / normalized_left[:, 2:3]
    normalized_right = normalized_right[:, :2] / normalized_right[:, 2:3]
    essential, mask = cv2.findEssentialMat(
        normalized_left,
        normalized_right,
        focal=1.0,
        pp=(0.0, 0.0),
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1e-3,
        maxIters=20000,
    )
    if essential is None or mask is None:
        return None
    mask = mask.reshape(-1).astype(bool)
    if mask.sum() < 20:
        return None
    fundamental = (
        np.linalg.inv(right_k).T
        @ essential
        @ np.linalg.inv(left_k)
    )
    return fundamental, mask


def line_segment(
    line: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    a, b, c = line
    intersections = []
    if abs(b) > 1e-9:
        for x in (0.0, width - 1.0):
            y = -(a * x + c) / b
            if -1e-6 <= y <= height - 1 + 1e-6:
                intersections.append((x, y))
    if abs(a) > 1e-9:
        for y in (0.0, height - 1.0):
            x = -(b * y + c) / a
            if -1e-6 <= x <= width - 1 + 1e-6:
                intersections.append((x, y))
    unique = []
    for point in intersections:
        if not any(
            abs(point[0] - other[0]) < 1e-3
            and abs(point[1] - other[1]) < 1e-3
            for other in unique
        ):
            unique.append(point)
    if len(unique) < 2:
        return None
    best = None
    for first_index in range(len(unique)):
        for second_index in range(first_index + 1, len(unique)):
            distance = np.linalg.norm(
                np.asarray(unique[first_index])
                - np.asarray(unique[second_index])
            )
            if best is None or distance > best[0]:
                best = (
                    distance,
                    np.asarray(unique[first_index]),
                    np.asarray(unique[second_index]),
                )
    if best is None or best[0] < 1.0:
        return None
    return best[1], best[2]


def sample_patch(
    image: np.ndarray,
    x: float,
    y: float,
    radius: int,
) -> np.ndarray | None:
    height, width = image.shape
    x_int = int(round(x))
    y_int = int(round(y))
    if (
        x_int < radius
        or y_int < radius
        or x_int >= width - radius
        or y_int >= height - radius
    ):
        return None
    return image[
        y_int - radius : y_int + radius + 1,
        x_int - radius : x_int + radius + 1,
    ].reshape(-1)


def ncc(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None:
        return -1.0
    first = first.astype(np.float64)
    second = second.astype(np.float64)
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator < 1e-9:
        return -1.0
    return float(np.dot(first, second) / denominator)


def score_pixels(
    left: np.ndarray,
    right: np.ndarray,
    left_point: np.ndarray,
    right_points: np.ndarray,
) -> np.ndarray:
    radii = (2, 5, 10)
    scale_scores = []
    for radius in radii:
        left_patch = sample_patch(
            left,
            float(left_point[0]),
            float(left_point[1]),
            radius,
        )
        scores = np.asarray(
            [
                ncc(
                    left_patch,
                    sample_patch(
                        right,
                        float(point[0]),
                        float(point[1]),
                        radius,
                    ),
                )
                for point in right_points
            ],
            dtype=np.float64,
        )
        scale_scores.append(scores)
    return (
        0.2 * scale_scores[0]
        + 0.3 * scale_scores[1]
        + 0.5 * scale_scores[2]
    )


def coarse_to_fine_match(
    left: np.ndarray,
    right: np.ndarray,
    left_point: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    candidates: int,
    refine_levels: int,
) -> tuple[np.ndarray, float]:
    current_candidates = np.linspace(first, second, candidates)
    chosen = current_candidates[0]
    best_score = -1.0
    step = np.linalg.norm(second - first) / max(candidates - 1, 1)
    for level in range(max(refine_levels, 1)):
        scores = score_pixels(
            left,
            right,
            left_point,
            current_candidates,
        )
        best_index = int(np.argmax(scores))
        chosen = current_candidates[best_index]
        best_score = float(scores[best_index])
        if level + 1 >= refine_levels or step < 0.1:
            break
        next_step = max(step / 5.0, 0.2)
        current_candidates = np.linspace(
            chosen - step,
            chosen + step,
            11,
        )
        step = next_step
    return chosen, best_score


def main() -> int:
    args = parse_args()
    calibration = load_flsea_calibration(args.calibration)
    left_k = calibration.left_k.copy()
    right_k = calibration.right_k.copy()
    left_k[0, :] *= args.width / float(calibration.width)
    left_k[1, :] *= args.height / float(calibration.height)
    right_k[0, :] *= args.width / float(calibration.width)
    right_k[1, :] *= args.height / float(calibration.height)
    report = {"folds": {}}
    all_errors = []
    all_scores = []
    for fold in range(4):
        records = evenly_spaced_rows(
            read_jsonl(
                args.fold_root / f"fold{fold}" / "test_eval.jsonl"
            ),
            args.max_frames,
        )
        frame_rows = []
        fold_errors = []
        for record in records:
            left = load_rgb(
                args.root / record["image"],
                args.height,
                args.width,
            )
            right = load_rgb(
                right_path(args.root, str(record["image"])),
                args.height,
                args.width,
            )
            left = cv2.undistort(
                gray_tensor(left, args.height, args.width),
                left_k,
                calibration.left_dist,
            )
            right = cv2.undistort(
                gray_tensor(right, args.height, args.width),
                right_k,
                calibration.right_dist,
            )
            points_left, points_right, _ = mutual_sift_matches(
                left,
                right,
                args.max_features,
            )
            if len(points_left) < 20:
                continue
            fundamental_result = estimate_fundamental(
                points_left,
                points_right,
                left_k,
                right_k,
            )
            if fundamental_result is None:
                continue
            fundamental, inliers = fundamental_result
            points_left = points_left[inliers]
            points_right = points_right[inliers]
            if len(points_left) > args.max_points:
                selected_indices = np.linspace(
                    0,
                    len(points_left) - 1,
                    args.max_points,
                ).astype(np.int64)
                points_left = points_left[selected_indices]
                points_right = points_right[selected_indices]
            frame_errors = []
            frame_scores = []
            for left_point, expected_right in zip(points_left, points_right):
                line = fundamental @ np.asarray(
                    [left_point[0], left_point[1], 1.0]
                )
                segment = line_segment(line, args.width, args.height)
                if segment is None:
                    continue
                first, second = segment
                chosen, best_score = coarse_to_fine_match(
                    left,
                    right,
                    left_point,
                    first,
                    second,
                    args.candidates,
                    args.refine_levels,
                )
                error = float(np.linalg.norm(chosen - expected_right))
                frame_errors.append(error)
                frame_scores.append(best_score)
            if frame_errors:
                frame_errors_array = np.asarray(frame_errors)
                frame_scores_array = np.asarray(frame_scores)
                fold_errors.extend(frame_errors)
                all_errors.extend(frame_errors)
                all_scores.extend(frame_scores)
                frame_rows.append(
                    {
                        "frame": int(record["frame_id"]),
                        "points": len(frame_errors),
                        "pixel_error_median": float(
                            np.median(frame_errors_array)
                        ),
                        "hit_at_2px": float(
                            np.mean(frame_errors_array <= 2.0)
                        ),
                        "hit_at_5px": float(
                            np.mean(frame_errors_array <= 5.0)
                        ),
                        "median_score": float(
                            np.median(frame_scores_array)
                        ),
                    }
                )
        report["folds"][f"fold{fold}"] = {
            "frames": len(frame_rows),
            "pixel_error_median": (
                float(np.median(fold_errors)) if fold_errors else None
            ),
            "frame_rows": frame_rows,
        }
    errors = np.asarray(all_errors, dtype=np.float64)
    scores = np.asarray(all_scores, dtype=np.float64)
    high_error = (
        errors >= np.quantile(errors, 0.8)
        if len(errors)
        else np.zeros(0, dtype=bool)
    )
    if len(errors) >= 40:
        from arc_depth.independent_geometry import auroc, safe_spearman

        high_error_auc = auroc(high_error, -scores)
        score_error_rho = safe_spearman(scores, errors)
    else:
        high_error_auc = None
        score_error_rho = None
    report["summary"] = {
        "points": int(len(errors)),
        "pixel_error_median": float(np.median(errors)) if len(errors) else None,
        "pixel_error_p90": float(np.quantile(errors, 0.9))
        if len(errors)
        else None,
        "hit_at_2px": float(np.mean(errors <= 2.0)) if len(errors) else None,
        "hit_at_5px": float(np.mean(errors <= 5.0)) if len(errors) else None,
        "top_score_high_error_auroc": high_error_auc,
        "score_error_spearman": score_error_rho,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
