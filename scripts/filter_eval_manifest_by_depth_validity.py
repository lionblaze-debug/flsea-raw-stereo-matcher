from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration  # noqa: E402
from arc_depth.raw_stereo import (  # noqa: E402
    undistort_then_resize_depth,
)
from train_raw_separate_stereo_matcher import (  # noqa: E402
    raw_right_depth_path,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter evaluation records by valid LFT/RGT depth coverage "
            "after the exact evaluator preprocessing."
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--out",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
    )
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--min-valid-pixels", type=int, default=100)
    return parser.parse_args()


def count_valid_after_preprocessing(
    root: Path,
    record: dict,
    calibration,
    height: int,
    width: int,
) -> dict[str, object]:
    left_path = root / str(record["depth"])
    right_path = raw_right_depth_path(
        root,
        str(record["depth"]),
    )
    if not right_path.exists():
        return {
            "valid_left": 0,
            "valid_right": 0,
            "valid_both": 0,
            "reason": "missing_right_depth",
        }
    try:
        left = undistort_then_resize_depth(
            tifffile.imread(str(left_path)).astype(np.float32),
            calibration.left_k,
            calibration.left_dist,
            width,
            height,
        )
    except Exception as exc:
        return {
            "valid_left": 0,
            "valid_right": 0,
            "valid_both": 0,
            "reason": f"left_read_error:{type(exc).__name__}",
            "error": str(exc)[:240],
        }
    try:
        right = undistort_then_resize_depth(
            tifffile.imread(str(right_path)).astype(np.float32),
            calibration.right_k,
            calibration.right_dist,
            width,
            height,
        )
    except Exception as exc:
        return {
            "valid_left": 0,
            "valid_right": 0,
            "valid_both": 0,
            "reason": f"right_read_error:{type(exc).__name__}",
            "error": str(exc)[:240],
        }
    valid_left = np.isfinite(left) & (left > 0)
    valid_right = np.isfinite(right) & (right > 0)
    valid_both = valid_left & valid_right
    return {
        "valid_left": int(valid_left.sum()),
        "valid_right": int(valid_right.sum()),
        "valid_both": int(valid_both.sum()),
        "reason": "ok",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    if len(args.manifest) != len(args.out):
        raise ValueError(
            "--manifest and --out must be supplied equally often"
        )
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    report = {
        "root": str(args.root),
        "height": int(args.height),
        "width": int(args.width),
        "min_valid_pixels": int(args.min_valid_pixels),
        "manifests": {},
    }
    for manifest_path, out_path in zip(
        args.manifest,
        args.out,
    ):
        rows = read_jsonl(manifest_path)
        kept = []
        rejected = []
        per_scene: dict[str, dict[str, int]] = {}
        for record in rows:
            scene = str(record.get("scene", ""))
            stats = count_valid_after_preprocessing(
                args.root,
                record,
                calibration,
                args.height,
                args.width,
            )
            scene_counts = per_scene.setdefault(
                scene,
                {"total": 0, "kept": 0, "rejected": 0},
            )
            scene_counts["total"] += 1
            if (
                int(stats["valid_both"]) >= args.min_valid_pixels
            ):
                kept.append(record)
                scene_counts["kept"] += 1
            else:
                scene_counts["rejected"] += 1
                rejected.append(
                    {
                        "scene": scene,
                        "frame_id": record.get("frame_id"),
                        "depth": record.get("depth"),
                        **stats,
                    }
                )
        write_jsonl(out_path, kept)
        report["manifests"][str(manifest_path)] = {
            "out": str(out_path),
            "input_records": len(rows),
            "output_records": len(kept),
            "rejected_records": len(rejected),
            "per_scene": per_scene,
            "rejected": rejected,
        }
        print(
            json.dumps(
                {
                    "manifest": str(manifest_path),
                    "out": str(out_path),
                    "input": len(rows),
                    "output": len(kept),
                    "rejected": len(rejected),
                    "per_scene": per_scene,
                }
            ),
            flush=True,
        )
    if args.summary is not None:
        args.summary.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.summary.write_text(
            json.dumps(report, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
