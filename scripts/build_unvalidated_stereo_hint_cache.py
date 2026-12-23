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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.p1_data import scaled_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build matched-budget, unvalidated sparse stereo hints "
            "without cross-frame PnP or source-depth cycle checks"
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, default=None)
    parser.add_argument("--temporal-cache-root", type=Path, required=True)
    parser.add_argument("--semidense-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--ratio", type=float, default=0.80)
    parser.add_argument("--max-points-per-frame", type=int, default=512)
    parser.add_argument(
        "--budget-mode",
        choices=("all_candidates", "matched_validated"),
        default="all_candidates",
    )
    parser.add_argument(
        "--allow-missing-temporal-cache",
        action="store_true",
    )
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
            target = str(record["target_image"])
            unique.setdefault(target, record)
    return {
        target: [str(item) for item in record.get("source_images", [])]
        for target, record in unique.items()
    }


def gray_undistorted(
    image_path: Path,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    image = tifffile.imread(str(image_path))
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.undistort(
        gray,
        camera_matrix,
        distortion,
    )


def match_features(
    first: np.ndarray,
    second: np.ndarray,
    max_features: int,
    ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=max_features)
    kp_first, desc_first = sift.detectAndCompute(first, None)
    kp_second, desc_second = sift.detectAndCompute(second, None)
    if (
        desc_first is None
        or desc_second is None
        or len(kp_first) < 20
        or len(kp_second) < 20
    ):
        return np.empty((0, 2)), np.empty((0, 2))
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
        return np.empty((0, 2)), np.empty((0, 2))
    points_first = np.asarray(
        [kp_first[item.queryIdx].pt for item in selected],
        dtype=np.float64,
    )
    points_second = np.asarray(
        [kp_second[item.trainIdx].pt for item in selected],
        dtype=np.float64,
    )
    return points_first, points_second


def load_semidense(
    path: Path,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        depth = np.squeeze(np.asarray(data["depth_map"], dtype=np.float32))
        confidence = np.squeeze(
            np.asarray(data["confidence_map"], dtype=np.float32)
        )
        source_height = int(data["height"])
        source_width = int(data["width"])
    if source_height != height or source_width != width:
        depth = cv2.resize(
            depth,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        confidence = cv2.resize(
            confidence,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
    return depth, confidence


def valid_track_count(depth: np.ndarray, weight: np.ndarray) -> int:
    valid = (
        np.isfinite(depth)
        & (depth > 0)
        & np.isfinite(weight)
        & (weight > 0)
    )
    return int(valid.sum())


def build_one(
    task: tuple[
        str,
        list[str],
        str,
        str,
        str,
        str,
        int,
        int,
        int,
        float,
        int,
        str,
        bool,
    ],
) -> dict:
    (
        target_image,
        source_images,
        root_text,
        temporal_root_text,
        semidense_root_text,
        out_root_text,
        height,
        width,
        max_features,
        ratio,
        max_points_per_frame,
        budget_mode,
        allow_missing_temporal_cache,
    ) = task
    root = Path(root_text)
    temporal_root = Path(temporal_root_text)
    semidense_root = Path(semidense_root_text)
    out_root = Path(out_root_text)
    relative = Path(target_image).with_suffix(".npz")
    cache_path = temporal_root / relative
    semidense_path = semidense_root / relative
    output_path = out_root / relative

    if not semidense_path.exists():
        return {
            "target_image": target_image,
            "status": "missing_input",
        }

    if cache_path.exists():
        with np.load(cache_path) as cache_data:
            validated_depth = np.asarray(
                cache_data["track_depth_map"],
                dtype=np.float32,
            )
            validated_weight = np.asarray(
                cache_data["track_weight_map"],
                dtype=np.float32,
            )
            payload = {
                key: np.array(cache_data[key], copy=True)
                for key in cache_data.files
                if key
                not in {
                    "pairs",
                    "track_depth_map",
                    "track_weight_map",
                }
            }
        validated_count = valid_track_count(
            validated_depth,
            validated_weight,
        )
        if validated_count <= 0 and not allow_missing_temporal_cache:
            return {
                "target_image": target_image,
                "status": "empty_validated_cache",
            }
    elif allow_missing_temporal_cache:
        payload = {}
        validated_count = 0
    else:
        return {
            "target_image": target_image,
            "status": "missing_input",
        }
    if (
        budget_mode == "matched_validated"
        and validated_count <= 0
    ):
        return {
            "target_image": target_image,
            "status": "missing_validated_budget",
        }
    calibration = load_flsea_calibration(
        root / "calibration" / "dive1_2025_recalc.yaml"
    )
    camera_matrix = scaled_k(
        calibration.left_k,
        calibration.width,
        calibration.height,
        width,
        height,
    ).numpy().astype(np.float64)
    distortion = np.asarray(
        calibration.left_dist,
        dtype=np.float64,
    )
    target_gray = gray_undistorted(
        root / target_image,
        camera_matrix,
        distortion,
        height,
        width,
    )
    target_depth, target_confidence = load_semidense(
        semidense_path,
        width,
        height,
    )

    candidates: dict[tuple[int, int], tuple[float, float]] = {}
    raw_match_total = 0
    valid_target_total = 0
    for source_image in source_images:
        source_path = root / source_image
        if not source_path.exists():
            continue
        source_gray = gray_undistorted(
            source_path,
            camera_matrix,
            distortion,
            height,
            width,
        )
        first_points, _ = match_features(
            target_gray,
            source_gray,
            max_features,
            ratio,
        )
        raw_match_total += int(len(first_points))
        if len(first_points) == 0:
            continue
        x = np.round(first_points[:, 0]).astype(int).clip(0, width - 1)
        y = np.round(first_points[:, 1]).astype(int).clip(0, height - 1)
        depth = target_depth[y, x]
        confidence = target_confidence[y, x]
        valid = (
            np.isfinite(depth)
            & np.isfinite(confidence)
            & (depth > 0)
            & (confidence > 0)
        )
        valid_target_total += int(valid.sum())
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
    if budget_mode == "matched_validated":
        target_budget = min(validated_count, max_points_per_frame)
        deficit = max(target_budget - candidate_count, 0)
    else:
        target_budget = min(candidate_count, max_points_per_frame)
        deficit = 0
    if candidate_count > target_budget:
        digest = hashlib.sha256(
            target_image.encode("utf-8")
        ).digest()
        seed_value = int.from_bytes(digest[:8], "little")
        indices = np.random.default_rng(seed_value).choice(
            candidate_count,
            size=target_budget,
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

    payload.update(
        {
            "track_depth_map": hint_depth,
            "track_weight_map": hint_weight,
            "pairs": np.asarray(
                json.dumps(
                    {
                        "mode": "unvalidated_stereo_candidates",
                        "source_images": source_images,
                    }
                )
            ),
            "hint_mode": np.asarray(f"unvalidated_{budget_mode}"),
            "hint_target_count": np.asarray(
                target_budget,
                dtype=np.int32,
            ),
            "hint_candidate_count": np.asarray(
                candidate_count,
                dtype=np.int32,
            ),
            "hint_validated_count": np.asarray(
                validated_count,
                dtype=np.int32,
            ),
            "hint_deficit_count": np.asarray(
                deficit,
                dtype=np.int32,
            ),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp")
    with temporary_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary_path.replace(output_path)
    return {
        "target_image": target_image,
        "status": "saved",
        "source_count": len(source_images),
        "raw_match_total": raw_match_total,
        "valid_target_total": valid_target_total,
        "candidate_count": candidate_count,
        "validated_count": validated_count,
        "target_budget": target_budget,
        "saved_count": int((hint_weight > 0).sum()),
        "deficit": deficit,
        "candidate_minus_validated": candidate_count - validated_count,
    }


def percentile(values: list[int], name: str) -> dict[str, float | None]:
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
    target_filter: set[str] | None = None
    if args.target_manifest is not None:
        target_filter = set()
        for line in args.target_manifest.read_text(
            encoding="utf-8"
        ).splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            target_filter.add(str(record["target_image"]))
    tasks = []
    for target_image, source_images in sorted(source_map.items()):
        if target_filter is not None and target_image not in target_filter:
            continue
        relative = Path(target_image).with_suffix(".npz")
        if (
            not args.allow_missing_temporal_cache
            and not (args.temporal_cache_root / relative).exists()
        ):
            continue
        tasks.append(
            (
                target_image,
                source_images,
                str(args.root),
                str(args.temporal_cache_root),
                str(args.semidense_root),
                str(args.out),
                args.height,
                args.width,
                args.max_features,
                args.ratio,
                args.max_points_per_frame,
                args.budget_mode,
                bool(args.allow_missing_temporal_cache),
            )
        )
    rows = []
    if args.workers <= 1:
        for index, task in enumerate(tasks):
            row = build_one(task)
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
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            for index, row in enumerate(
                executor.map(build_one, tasks, chunksize=4)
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
    summary = {
        "mode": f"unvalidated_{args.budget_mode}",
        "tasks": len(tasks),
        "saved": len(saved),
        "status_counts": {
            status: sum(row.get("status") == status for row in rows)
            for status in sorted(
                {str(row.get("status")) for row in rows}
            )
        },
        "deficit_frames": sum(
            int(row.get("deficit", 0) > 0) for row in saved
        ),
        "exact_target_budget_frames": sum(
            int(row.get("deficit", 0) == 0) for row in saved
        ),
        "distributions": {
            name: percentile(
                [int(row[key]) for row in saved],
                name,
            )
            for name, key in (
                ("candidate_count", "candidate_count"),
                ("validated_count", "validated_count"),
                ("target_budget", "target_budget"),
                ("saved_count", "saved_count"),
                ("deficit", "deficit"),
                (
                    "candidate_minus_validated",
                    "candidate_minus_validated",
                ),
            )
        },
        "rows": rows,
    }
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
                "deficit_frames": summary["deficit_frames"],
                "exact_target_budget_frames": summary[
                    "exact_target_budget_frames"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
