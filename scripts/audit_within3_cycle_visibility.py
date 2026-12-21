from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration  # noqa: E402
from arc_depth.camera_model import warp_cross_camera  # noqa: E402
from arc_depth.independent_geometry import (  # noqa: E402
    auroc,
    evenly_spaced_rows,
)
from arc_depth.raw_stereo import (  # noqa: E402
    normalize_independently,
    raw_right_path,
    read_raw_rgb,
    undistort_then_resize,
    undistort_then_resize_depth,
)
from audit_bidirectional_visibility import (  # noqa: E402
    clean_boundary_masks,
    compute_auroc_group,
    feature_masks,
    load_matcher,
    per_frame_normalized,
)
from audit_stereo_visibility_boundary import (  # noqa: E402
    scaled_camera_matrix,
    visibility_masks,
)
from train_raw_separate_stereo_matcher import (  # noqa: E402
    raw_right_depth_path,
    read_jsonl,
)


SCENES = ("canyon1", "canyon2", "rock_garden2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clean three-scene audit of bidirectional stereo cycle "
            "visibility on balanced within3 checkpoints."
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
        "--tag",
        default="within3_balanced_20261221",
    )
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument(
        "--manifest-name",
        default="test_eval_valid.jsonl",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=SCENES,
    )
    parser.add_argument("--frames-per-scene", type=int, default=32)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def empty_accumulator() -> dict[str, dict[str, object]]:
    return {
        group: {
            "labels": [],
            "scores": {},
            "frames": 0,
        }
        for group in (
            "occlusion_all",
            "occlusion_boundary",
            "boundary_localization",
        )
    }


def add_group_values(
    accumulator: dict[str, dict[str, object]],
    group: str,
    mask: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
) -> None:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    entry = accumulator[group]
    entry["labels"].append(
        np.asarray(labels, dtype=bool)[mask]
    )
    score_store = entry["scores"]
    for name, values in scores.items():
        if name not in score_store:
            score_store[name] = []
        score_store[name].append(
            np.asarray(values, dtype=np.float32)[mask]
        )
    entry["frames"] += 1


def finish_groups(
    accumulator: dict[str, dict[str, object]],
) -> dict[str, object]:
    output = {}
    for group, entry in accumulator.items():
        label_parts = entry["labels"]
        if not label_parts:
            output[group] = {
                "frames": 0,
                "positive_pixels": 0,
                "negative_pixels": 0,
                "auroc": {},
            }
            continue
        labels = np.concatenate(label_parts, axis=0)
        scores = {
            name: np.concatenate(parts, axis=0)
            for name, parts in entry["scores"].items()
        }
        output[group] = {
            "frames": int(entry["frames"]),
            **compute_auroc_group(labels, scores),
        }
    return output


def main() -> int:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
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
    inverse_transform = torch.linalg.inv(transform)
    left_k_vis = left_k_np.astype(np.float32)
    right_k_vis = right_k_np.astype(np.float32)

    checkpoint = (
        args.project_root
        / "runs/RAW_WITHIN3"
        / args.tag
        / args.arm
        / f"seed{args.seed}/best.pt"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(str(checkpoint))
    model = load_matcher(checkpoint, device)

    manifest_path = (
        args.project_root
        / "manifests_protocols/within3_temporal"
        / args.manifest_name
    )
    all_rows = read_jsonl(manifest_path)

    report = {
        "protocol": {
            "manifest": str(manifest_path),
            "tag": args.tag,
            "arm": args.arm,
            "seed": str(args.seed),
            "scenes": list(args.scenes),
            "frames_per_scene": int(args.frames_per_scene),
            "height": int(args.height),
            "width": int(args.width),
            "checkpoint": str(checkpoint),
            "k_convention": "scaled_camera_matrix",
        },
        "scenes": {},
    }

    zero_distortion = torch.zeros(
        (1, 4),
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        for scene in args.scenes:
            scene_rows = [
                row for row in all_rows
                if str(row.get("scene")) == scene
            ]
            selected = evenly_spaced_rows(
                scene_rows,
                args.frames_per_scene,
            )
            accumulator = empty_accumulator()
            processed = 0
            skipped = 0
            for record in selected:
                image_key = str(record["image"])
                left_raw, _ = read_raw_rgb(
                    args.root / image_key
                )
                right_raw, _ = read_raw_rgb(
                    raw_right_path(args.root, image_key)
                )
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
                left_depth = undistort_then_resize_depth(
                    tifffile.imread(
                        str(args.root / record["depth"])
                    ).astype(np.float32),
                    calibration.left_k,
                    calibration.left_dist,
                    args.width,
                    args.height,
                )
                right_depth_path = raw_right_depth_path(
                    args.root,
                    str(record["depth"]),
                )
                right_depth = undistort_then_resize_depth(
                    tifffile.imread(
                        str(right_depth_path)
                    ).astype(np.float32),
                    calibration.right_k,
                    calibration.right_dist,
                    args.width,
                    args.height,
                )
                valid_both = (
                    np.isfinite(left_depth)
                    & (left_depth > 0)
                    & np.isfinite(right_depth)
                    & (right_depth > 0)
                )
                if int(valid_both.sum()) < 100:
                    skipped += 1
                    continue
                visibility = visibility_masks(
                    left_depth,
                    right_depth,
                    left_k_vis,
                    right_k_vis,
                    transform_np,
                )
                masks_full = clean_boundary_masks(
                    left_depth,
                    visibility,
                )
                left_tensor = (
                    torch.from_numpy(
                        left_image.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device)
                )
                right_tensor = (
                    torch.from_numpy(
                        right_image.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device)
                )
                output_lr, output_rl, _ = (
                    model.forward_bidirectional_features(
                        left_tensor,
                        right_tensor,
                        left_k,
                        right_k,
                        transform,
                        inverse_transform,
                    )
                )
                feature_height = output_lr["depth"].shape[-2]
                feature_width = output_lr["depth"].shape[-1]
                masks = feature_masks(
                    masks_full,
                    feature_height,
                    feature_width,
                )
                left_k_feature = model._rescale_k(
                    left_k,
                    args.width,
                    args.height,
                    feature_width,
                    feature_height,
                )
                right_k_feature = model._rescale_k(
                    right_k,
                    args.width,
                    args.height,
                    feature_width,
                    feature_height,
                )
                right_depth_in_left, valid_cycle = (
                    warp_cross_camera(
                        output_rl["depth"],
                        output_lr["depth"],
                        left_k_feature,
                        right_k_feature,
                        transform,
                        "radtan",
                        zero_distortion,
                        zero_distortion,
                    )
                )
                right_entropy_in_left, _ = (
                    warp_cross_camera(
                        output_rl["entropy"],
                        output_lr["depth"],
                        left_k_feature,
                        right_k_feature,
                        transform,
                        "radtan",
                        zero_distortion,
                        zero_distortion,
                    )
                )
                left_depth_feature = output_lr["depth"][0, 0]
                cycle_error = torch.abs(
                    torch.log(
                        left_depth_feature.clamp_min(1e-6)
                    )
                    - torch.log(
                        right_depth_in_left[0, 0].clamp_min(
                            1e-6
                        )
                    )
                )
                cycle_error = torch.where(
                    valid_cycle[0, 0] > 0.5,
                    cycle_error,
                    torch.ones_like(cycle_error),
                )
                pmax_lr = output_lr["probabilities"].max(
                    dim=1,
                    keepdim=True,
                ).values
                right_pmax = output_rl["probabilities"].max(
                    dim=1,
                    keepdim=True,
                ).values
                right_pmax_in_left, _ = warp_cross_camera(
                    right_pmax,
                    output_lr["depth"],
                    left_k_feature,
                    right_k_feature,
                    transform,
                    "radtan",
                    zero_distortion,
                    zero_distortion,
                )
                bilateral_confidence = torch.minimum(
                    pmax_lr,
                    right_pmax_in_left,
                )
                cycle_confidence = torch.exp(
                    -cycle_error / 0.20
                )
                combined_confidence = (
                    bilateral_confidence
                    * cycle_confidence.unsqueeze(0).unsqueeze(0)
                )
                scores = {
                    "entropy_lr": output_lr["entropy"][0, 0]
                    .cpu().numpy(),
                    "negative_pmax_lr": -pmax_lr[0, 0]
                    .cpu().numpy(),
                    "cycle_error": cycle_error.cpu().numpy(),
                    "negative_bilateral_confidence": (
                        -bilateral_confidence[0, 0].cpu().numpy()
                    ),
                    "negative_combined_confidence": (
                        -combined_confidence[0, 0].cpu().numpy()
                    ),
                    "entropy_rl_warped": right_entropy_in_left[
                        0, 0
                    ].cpu().numpy(),
                }
                reference_mask = (
                    masks["visible_all"]
                    | masks["occluded_all"]
                )
                cycle_z, cycle_rank = per_frame_normalized(
                    scores["cycle_error"],
                    reference_mask,
                )
                scores["cycle_error_z"] = cycle_z
                scores["cycle_error_rank"] = cycle_rank

                add_group_values(
                    accumulator,
                    "occlusion_all",
                    masks["visible_all"]
                    | masks["occluded_all"],
                    masks["occluded_all"],
                    scores,
                )
                add_group_values(
                    accumulator,
                    "occlusion_boundary",
                    masks["visible_boundary"]
                    | masks["occluded_boundary"],
                    masks["occluded_boundary"],
                    scores,
                )
                add_group_values(
                    accumulator,
                    "boundary_localization",
                    masks["visible_boundary"]
                    | masks["visible_nonboundary"],
                    masks["visible_boundary"],
                    scores,
                )
                processed += 1

            report["scenes"][scene] = {
                "selected_frames": len(selected),
                "processed_frames": processed,
                "skipped_frames": skipped,
                "groups": finish_groups(accumulator),
            }
            print(
                json.dumps(
                    {
                        "event": "scene_done",
                        "scene": scene,
                        "processed": processed,
                        "skipped": skipped,
                        "occlusion_all_cycle_auroc": report[
                            "scenes"
                        ][scene]["groups"]["occlusion_all"][
                            "auroc"
                        ].get("cycle_error"),
                    }
                ),
                flush=True,
            )

    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
