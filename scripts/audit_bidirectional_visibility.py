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
from arc_depth.camera_model import warp_cross_camera
from arc_depth.independent_geometry import (
    auroc,
    evenly_spaced_rows,
)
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
from audit_stereo_visibility_boundary import (
    scaled_camera_matrix,
    visibility_masks,
)
from train_stereo_costvolume_matcher import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline GT audit of bidirectional stereo cycle/visibility "
            "confidence signals"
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
    parser.add_argument("--frames-per-fold", type=int, default=32)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def matcher_checkpoint(
    project_root: Path,
    fold: int,
) -> Path:
    if fold == 0:
        return (
            project_root
            / "runs/RAW_SEPARATE_BOUNDARY_WEIGHTED/"
            "fold0/best.pt"
        )
    return (
        project_root
        / "runs/RAW_SEPARATE_BOUNDARY_WEIGHTED_FOLDS"
        / f"fold{fold}/best.pt"
    )


def load_matcher(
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
        input_mode=str(config.get("input_mode", "rgb")),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def resize_mask(
    mask: np.ndarray,
    height: int,
    width: int,
    threshold: float,
) -> np.ndarray:
    coverage = cv2.resize(
        mask.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    return coverage >= threshold


def clean_boundary_masks(
    gt: np.ndarray,
    visibility: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    valid = np.isfinite(gt) & (gt > 0)
    interior = (
        cv2.erode(
            valid.astype(np.uint8),
            np.ones((9, 9), dtype=np.uint8),
        )
        > 0
    )
    if not interior.any():
        empty = np.zeros_like(valid)
        return {
            "visible_all": empty,
            "occluded_all": empty,
            "visible_boundary": empty,
            "occluded_boundary": empty,
            "visible_nonboundary": empty,
        }
    fill_value = float(np.median(gt[interior]))
    filled = np.where(valid, gt, fill_value).astype(np.float32)
    log_depth = np.log(np.maximum(filled, 1e-6))
    gx = cv2.Sobel(log_depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_depth, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)
    gradient[~interior] = 0.0
    threshold = float(
        np.quantile(gradient[interior], 0.90)
    )
    edge = interior & (gradient >= threshold)
    boundary = (
        cv2.dilate(
            edge.astype(np.uint8),
            np.ones((7, 7), dtype=np.uint8),
        ).astype(bool)
        & interior
    )
    visible = visibility["visible"] & valid & interior
    occluded = visibility["occluded"] & valid & interior
    return {
        "visible_all": visible,
        "occluded_all": occluded,
        "visible_boundary": visible & boundary,
        "occluded_boundary": occluded & boundary,
        "visible_nonboundary": visible & ~boundary,
    }


def feature_masks(
    masks: dict[str, np.ndarray],
    height: int,
    width: int,
) -> dict[str, np.ndarray]:
    return {
        "visible_all": resize_mask(
            masks["visible_all"],
            height,
            width,
            0.50,
        ),
        "occluded_all": resize_mask(
            masks["occluded_all"],
            height,
            width,
            0.50,
        ),
        "visible_boundary": resize_mask(
            masks["visible_boundary"],
            height,
            width,
            0.10,
        ),
        "occluded_boundary": resize_mask(
            masks["occluded_boundary"],
            height,
            width,
            0.10,
        ),
        "visible_nonboundary": resize_mask(
            masks["visible_nonboundary"],
            height,
            width,
            0.50,
        ),
    }


def append_values(
    accumulator: dict[str, list[np.ndarray]],
    key: str,
    values: np.ndarray,
) -> None:
    if values.size:
        accumulator.setdefault(key, []).append(
            values.astype(np.float32).reshape(-1)
        )


def concatenate_accumulator(
    accumulator: dict[str, list[np.ndarray]],
) -> dict[str, np.ndarray]:
    return {
        key: np.concatenate(values, axis=0)
        for key, values in accumulator.items()
    }


def compute_auroc_group(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
) -> dict:
    labels = np.asarray(labels, dtype=bool)
    output = {
        "positive_pixels": int(np.sum(labels)),
        "negative_pixels": int(np.sum(~labels)),
        "auroc": {},
    }
    if (
        output["positive_pixels"] < 20
        or output["negative_pixels"] < 20
    ):
        for name in scores:
            output["auroc"][name] = None
        return output
    for name, values in scores.items():
        output["auroc"][name] = auroc(labels, values)
    return output


def per_frame_normalized(
    values: np.ndarray,
    reference_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    flat = values.reshape(-1).astype(np.float64)
    reference = values[reference_mask]
    reference = reference[np.isfinite(reference)]
    if reference.size < 20:
        reference = flat[np.isfinite(flat)]
    if reference.size:
        center = float(np.median(reference))
        q25, q75 = np.quantile(reference, [0.25, 0.75])
        scale = max(float(q75 - q25), 1e-3)
    else:
        center = 0.0
        scale = 1.0
    robust_z = (
        (values.astype(np.float64) - center) / scale
    ).astype(np.float32)
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty(flat.shape, dtype=np.float64)
    if len(flat) > 1:
        ranks[order] = np.linspace(
            0.0,
            1.0,
            len(flat),
            dtype=np.float64,
        )
    elif len(flat) == 1:
        ranks[order] = 0.5
    return robust_z, ranks.reshape(values.shape).astype(np.float32)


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
    left_k_vis_np = scaled_camera_matrix(
        calibration.left_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    ).astype(np.float32)
    right_k_vis_np = scaled_camera_matrix(
        calibration.right_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    ).astype(np.float32)
    transform_np = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float32,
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
    inverse_transform = torch.linalg.inv(transform)
    report = {
        "protocol": {
            "purpose": (
                "offline GT visibility audit of bidirectional stereo "
                "cycle/confidence signals; GT used only for evaluation"
            ),
            "folds": args.folds,
            "frames_per_fold": args.frames_per_fold,
            "height": args.height,
            "width": args.width,
        },
        "folds": {},
    }
    for fold in args.folds:
        checkpoint = matcher_checkpoint(
            args.project_root,
            fold,
        )
        model = load_matcher(checkpoint, device)
        protocol_dir = (
            args.project_root
            / "manifests_protocols/folds"
            / f"fold{fold}"
        )
        records = evenly_spaced_rows(
            read_jsonl(protocol_dir / "val_eval.jsonl"),
            args.frames_per_fold,
        )
        accumulate = {
            group: {
                "labels": [],
                **{
                    name: []
                    for name in (
                        "entropy_lr",
                        "negative_pmax_lr",
                        "entropy_rl_warped",
                        "negative_pmax_rl_warped",
                        "cycle_error",
                        "cycle_error_aligned",
                        "negative_cycle_confidence",
                        "negative_cycle_confidence_aligned",
                        "negative_bilateral_confidence",
                        "negative_combined_confidence",
                        "negative_top1_top2_margin",
                        "cycle_error_z",
                        "cycle_error_rank",
                        "negative_cycle_confidence_rank",
                        "negative_combined_confidence_rank",
                    )
                },
            }
            for group in (
                "occlusion_all",
                "occlusion_boundary",
                "boundary_localization",
            )
        }
        per_frame_auroc: dict[str, dict[str, list[float]]] = {
            group: {}
            for group in (
                "occlusion_all",
                "occlusion_boundary",
                "boundary_localization",
            )
        }
        frame_count = 0
        with torch.no_grad():
            for record in records:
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
                left_depth = undistort_then_resize_depth(
                    tifffile.imread(
                        str(args.root / record["depth"])
                    ).astype(np.float32),
                    calibration.left_k,
                    calibration.left_dist,
                    args.width,
                    args.height,
                )
                right_depth_path = (
                    args.root
                    / record["depth"].replace(
                        "/depth/LFT/",
                        "/depth/RGT/",
                    ).replace(
                        "LFT_",
                        "RGT_",
                        1,
                    )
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
                visibility = visibility_masks(
                    left_depth,
                    right_depth,
                    left_k_vis_np,
                    right_k_vis_np,
                    transform_np.astype(np.float64),
                )
                masks_full = clean_boundary_masks(
                    left_depth,
                    visibility,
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
                zero_distortion = torch.zeros(
                    (1, 4),
                    device=device,
                    dtype=left_tensor.dtype,
                )
                right_depth_in_left, valid_cycle = warp_cross_camera(
                    output_rl["depth"],
                    output_lr["depth"],
                    left_k_feature,
                    right_k_feature,
                    transform,
                    "radtan",
                    zero_distortion,
                    zero_distortion,
                )
                right_entropy_in_left, _ = warp_cross_camera(
                    output_rl["entropy"],
                    output_lr["depth"],
                    left_k_feature,
                    right_k_feature,
                    transform,
                    "radtan",
                    zero_distortion,
                    zero_distortion,
                )
                right_pmax = output_rl[
                    "probabilities"
                ].max(dim=1, keepdim=True).values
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
                valid_cycle_mask = (
                    valid_cycle[0, 0] > 0.5
                )
                log_left = torch.log(
                    left_depth_feature.clamp_min(1e-6)
                )
                log_right = torch.log(
                    right_depth_in_left[0, 0].clamp_min(
                        1e-6
                    )
                )
                if int(valid_cycle_mask.sum()) >= 20:
                    log_offset = torch.median(
                        (log_left - log_right)[
                            valid_cycle_mask
                        ]
                    )
                else:
                    log_offset = torch.zeros(
                        (),
                        device=device,
                    )
                cycle_error_aligned = torch.where(
                    valid_cycle_mask,
                    torch.abs(
                        log_left - log_right - log_offset
                    ),
                    torch.ones_like(cycle_error),
                )
                cycle_confidence = torch.exp(
                    -cycle_error / 0.20
                )
                cycle_confidence_aligned = torch.exp(
                    -cycle_error_aligned / 0.20
                )
                pmax_lr = output_lr[
                    "probabilities"
                ].max(dim=1, keepdim=True).values
                bilateral_confidence = torch.minimum(
                    pmax_lr,
                    right_pmax_in_left,
                )
                bilateral_confidence = torch.where(
                    valid_cycle > 0.5,
                    bilateral_confidence,
                    torch.zeros_like(bilateral_confidence),
                )
                combined_confidence = (
                    bilateral_confidence
                    * cycle_confidence.unsqueeze(0).unsqueeze(0)
                )
                top_logits = torch.topk(
                    output_lr["logits"],
                    2,
                    dim=1,
                ).values
                margin = (
                    top_logits[:, 0:1]
                    - top_logits[:, 1:2]
                )
                scores = {
                    "entropy_lr": output_lr["entropy"][
                        0, 0
                    ].cpu().numpy(),
                    "negative_pmax_lr": -pmax_lr[
                        0, 0
                    ].cpu().numpy(),
                    "entropy_rl_warped": right_entropy_in_left[
                        0, 0
                    ].cpu().numpy(),
                    "negative_pmax_rl_warped": -right_pmax_in_left[
                        0, 0
                    ].cpu().numpy(),
                    "cycle_error": cycle_error.cpu().numpy(),
                    "cycle_error_aligned": cycle_error_aligned.cpu().numpy(),
                    "negative_cycle_confidence": -cycle_confidence.cpu().numpy(),
                    "negative_cycle_confidence_aligned": -cycle_confidence_aligned.cpu().numpy(),
                    "negative_bilateral_confidence": -bilateral_confidence[
                        0, 0
                    ].cpu().numpy(),
                    "negative_combined_confidence": -combined_confidence[
                        0, 0
                    ].cpu().numpy(),
                    "negative_top1_top2_margin": -margin[
                        0, 0
                    ].cpu().numpy(),
                }
                reference_mask = (
                    masks["visible_all"]
                    | masks["occluded_all"]
                )
                cycle_error_z, cycle_error_rank = (
                    per_frame_normalized(
                        scores["cycle_error"],
                        reference_mask,
                    )
                )
                _, cycle_confidence_rank = (
                    per_frame_normalized(
                        -scores[
                            "negative_cycle_confidence"
                        ],
                        reference_mask,
                    )
                )
                _, combined_confidence_rank = (
                    per_frame_normalized(
                        -scores[
                            "negative_combined_confidence"
                        ],
                        reference_mask,
                    )
                )
                scores["cycle_error_z"] = cycle_error_z
                scores["cycle_error_rank"] = cycle_error_rank
                scores["negative_cycle_confidence_rank"] = (
                    -cycle_confidence_rank
                )
                scores["negative_combined_confidence_rank"] = (
                    -combined_confidence_rank
                )
                groups = {
                    "occlusion_all": (
                        masks["visible_all"]
                        | masks["occluded_all"],
                        masks["occluded_all"],
                    ),
                    "occlusion_boundary": (
                        masks["visible_boundary"]
                        | masks["occluded_boundary"],
                        masks["occluded_boundary"],
                    ),
                    "boundary_localization": (
                        masks["visible_boundary"]
                        | masks["visible_nonboundary"],
                        masks["visible_boundary"],
                    ),
                }
                for group, (
                    keep,
                    positive,
                ) in groups.items():
                    if not keep.any():
                        continue
                    labels_frame = positive[keep].astype(bool)
                    accumulate[group]["labels"].append(
                        positive[keep].astype(np.int8)
                    )
                    for name, values in scores.items():
                        selected = values[keep]
                        accumulate[group][name].append(
                            selected.astype(np.float32)
                        )
                        if (
                            int(labels_frame.sum()) >= 20
                            and int(
                                (~labels_frame).sum()
                            )
                            >= 20
                        ):
                            frame_value = auroc(
                                labels_frame,
                                selected,
                            )
                            if frame_value is not None:
                                per_frame_auroc[group].setdefault(
                                    name,
                                    [],
                                ).append(
                                    float(frame_value)
                                )
                frame_count += 1
        fold_result = {
            "checkpoint": str(checkpoint),
            "frames": frame_count,
        }
        for group, columns in accumulate.items():
            if not columns["labels"]:
                fold_result[group] = {
                    "positive_pixels": 0,
                    "negative_pixels": 0,
                    "auroc": {},
                    "per_frame_auroc": {},
                    "per_frame_count": {},
                }
                continue
            labels = np.concatenate(columns["labels"])
            scores = {
                name: np.concatenate(values)
                for name, values in columns.items()
                if name != "labels"
            }
            fold_result[group] = compute_auroc_group(
                labels,
                scores,
            )
            fold_result[group]["per_frame_auroc"] = {
                name: float(np.mean(values))
                if values
                else None
                for name, values in per_frame_auroc[
                    group
                ].items()
            }
            fold_result[group]["per_frame_count"] = {
                name: int(len(values))
                for name, values in per_frame_auroc[
                    group
                ].items()
            }
        report["folds"][f"fold{fold}"] = fold_result
        args.out.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(fold_result, indent=2), flush=True)

    aggregate = {}
    groups = (
        "occlusion_all",
        "occlusion_boundary",
        "boundary_localization",
    )
    for group in groups:
        metric_names = sorted(
            {
                name
                for fold in report["folds"].values()
                for name in fold[group]["auroc"]
            }
        )
        aggregate[group] = {
            name: float(
                np.mean(
                    [
                        fold[group]["auroc"][name]
                        for fold in report["folds"].values()
                        if fold[group]["auroc"].get(name)
                        is not None
                    ]
                )
            )
            for name in metric_names
        }
    report["aggregate"] = aggregate
    report["aggregate_per_frame"] = {
        group: {
            name: float(
                np.mean(
                    [
                        fold[group][
                            "per_frame_auroc"
                        ][name]
                        for fold in report["folds"].values()
                        if fold[group][
                            "per_frame_auroc"
                        ].get(name)
                        is not None
                    ]
                )
            )
            for name in sorted(
                {
                    name
                    for fold in report["folds"].values()
                    for name in fold[group][
                        "per_frame_auroc"
                    ]
                }
            )
        }
        for group in groups
    }
    args.out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print("AGGREGATE")
    print(json.dumps(aggregate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
