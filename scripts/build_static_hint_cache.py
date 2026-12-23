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
            "Build static target-frame sparse hints with per-frame counts "
            "matched to the tracked-hint cache"
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--semidense-root", type=Path, required=True)
    parser.add_argument("--tracked-cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, default=None)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--max-points-per-frame", type=int, default=512)
    parser.add_argument(
        "--selection-mode",
        choices=("random_semidense", "target_sift"),
        default="random_semidense",
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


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
    return cv2.undistort(gray, camera_matrix, distortion)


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


def candidate_items(
    mode: str,
    root: Path,
    relative: Path,
    target_depth: np.ndarray,
    target_confidence: np.ndarray,
    height: int,
    width: int,
    max_features: int,
) -> list[tuple[tuple[int, int], tuple[float, float]]]:
    if mode == "target_sift":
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
        target_gray = gray_undistorted(
            root / relative.with_suffix(".tif"),
            camera_matrix,
            np.asarray(calibration.left_dist, dtype=np.float64),
            height,
            width,
        )
        keypoints = cv2.SIFT_create(
            nfeatures=max_features
        ).detect(target_gray, None)
        points = np.asarray(
            [keypoint.pt for keypoint in keypoints],
            dtype=np.float64,
        )
        if len(points) == 0:
            return []
        x = np.round(points[:, 0]).astype(int).clip(0, width - 1)
        y = np.round(points[:, 1]).astype(int).clip(0, height - 1)
    else:
        valid_flat = (
            np.isfinite(target_depth)
            & np.isfinite(target_confidence)
            & (target_depth > 0)
            & (target_confidence > 0)
        ).reshape(-1)
        flat_indices = np.flatnonzero(valid_flat)
        y = (flat_indices // width).astype(int)
        x = (flat_indices % width).astype(int)
    depth = target_depth[y, x]
    confidence = target_confidence[y, x]
    valid = (
        np.isfinite(depth)
        & np.isfinite(confidence)
        & (depth > 0)
        & (confidence > 0)
    )
    candidates: dict[tuple[int, int], tuple[float, float]] = {}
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
    return sorted(candidates.items())


def build_one(
    task: tuple[
        str,
        str,
        str,
        str,
        str,
        int,
        int,
        int,
        int,
        str,
    ],
) -> dict:
    (
        relative_text,
        root_text,
        semidense_root_text,
        tracked_root_text,
        out_root_text,
        height,
        width,
        max_features,
        max_points_per_frame,
        selection_mode,
    ) = task
    relative = Path(relative_text)
    root = Path(root_text)
    semidense_root = Path(semidense_root_text)
    tracked_root = Path(tracked_root_text)
    out_root = Path(out_root_text)
    tracked_path = tracked_root / relative
    semidense_path = semidense_root / relative
    if not tracked_path.exists() or not semidense_path.exists():
        return {"relative": relative.as_posix(), "status": "missing_input"}

    with np.load(tracked_path) as tracked_data:
        tracked_depth = np.asarray(
            tracked_data["track_depth_map"],
            dtype=np.float32,
        )
        tracked_weight = np.asarray(
            tracked_data["track_weight_map"],
            dtype=np.float32,
        )
        payload = {
            key: np.array(tracked_data[key], copy=True)
            for key in tracked_data.files
            if key
            not in {
                "pairs",
                "track_depth_map",
                "track_weight_map",
                "hint_mode",
                "hint_target_count",
                "hint_candidate_count",
                "hint_validated_count",
                "hint_deficit_count",
            }
        }
    tracked_count = valid_track_count(tracked_depth, tracked_weight)
    if tracked_count <= 0:
        return {"relative": relative.as_posix(), "status": "empty_tracked"}
    target_budget = min(tracked_count, max_points_per_frame)

    target_depth, target_confidence = load_semidense(
        semidense_path,
        width,
        height,
    )
    items = candidate_items(
        selection_mode,
        root,
        relative,
        target_depth,
        target_confidence,
        height,
        width,
        max_features,
    )
    candidate_count = len(items)
    deficit = max(target_budget - candidate_count, 0)
    if candidate_count > target_budget:
        digest = hashlib.sha256(
            relative.as_posix().encode("utf-8")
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

    mode_name = f"static_{selection_mode}_matched_budget"
    payload.update(
        {
            "track_depth_map": hint_depth,
            "track_weight_map": hint_weight,
            "pairs": np.asarray(json.dumps({"mode": mode_name})),
            "hint_mode": np.asarray(mode_name),
            "hint_target_count": np.asarray(
                target_budget,
                dtype=np.int32,
            ),
            "hint_candidate_count": np.asarray(
                candidate_count,
                dtype=np.int32,
            ),
            "hint_tracked_reference_count": np.asarray(
                tracked_count,
                dtype=np.int32,
            ),
            "hint_deficit_count": np.asarray(
                deficit,
                dtype=np.int32,
            ),
        }
    )
    output_path = out_root / relative
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp")
    with temporary_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary_path.replace(output_path)
    return {
        "relative": relative.as_posix(),
        "status": "saved",
        "selection_mode": selection_mode,
        "candidate_count": candidate_count,
        "tracked_reference_count": tracked_count,
        "target_budget": target_budget,
        "saved_count": int((hint_weight > 0).sum()),
        "deficit": deficit,
    }


def percentile(values: list[int], name: str) -> dict[str, float | int | None]:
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
    target_filter: set[str] | None = None
    if args.target_manifest is not None:
        target_filter = {
            str(json.loads(line)["target_image"])
            for line in args.target_manifest.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        }
    relatives = []
    for path in sorted(args.tracked_cache_root.rglob("*.npz")):
        relative = path.relative_to(args.tracked_cache_root)
        target_image = relative.with_suffix(".tif").as_posix()
        if target_filter is not None and target_image not in target_filter:
            continue
        relatives.append(relative.as_posix())
    tasks = [
        (
            relative,
            str(args.root),
            str(args.semidense_root),
            str(args.tracked_cache_root),
            str(args.out),
            args.height,
            args.width,
            args.max_features,
            args.max_points_per_frame,
            args.selection_mode,
        )
        for relative in relatives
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
    saved = [row for row in rows if row["status"] == "saved"]
    summary = {
        "mode": f"static_{args.selection_mode}_matched_budget",
        "tasks": len(tasks),
        "saved": len(saved),
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})
        },
        "deficit_frames": sum(
            int(row["deficit"] > 0) for row in saved
        ),
        "distributions": {
            name: percentile(
                [int(row[key]) for row in saved],
                name,
            )
            for name, key in (
                ("candidate_count", "candidate_count"),
                ("tracked_reference_count", "tracked_reference_count"),
                ("target_budget", "target_budget"),
                ("saved_count", "saved_count"),
                ("deficit", "deficit"),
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
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
