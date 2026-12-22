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
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.camera_model import warp_cross_camera
from arc_depth.dual_depth import DualDepthNet
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.mono import disparity_to_depth
from arc_depth.p1_data import load_depth, load_rgb
from arc_depth.raw_stereo import (
    normalize_independently,
    read_raw_rgb,
    undistort_then_resize,
    undistort_then_resize_depth,
)
from audit_bidirectional_visibility import (
    clean_boundary_masks,
    load_matcher,
)
from audit_stereo_visibility_boundary import (
    scaled_camera_matrix,
    visibility_masks,
)
from train_raw_separate_stereo_matcher import (
    raw_right_depth_path,
    read_jsonl,
)


SCENE_TO_FOLD = {
    "canyon1": 3,
    "canyon2": 0,
    "rock_garden2": 2,
}

FEATURE_NAMES = (
    "p8_gradient",
    "texture",
    "raw_entropy",
    "raw_pmax",
    "raw_cycle_error",
    "raw_disagreement",
    "raw_gradient",
)

FEATURE_SETS = {
    "base": (0, 1),
    "base_plus_visibility": (0, 1, 2, 3, 4),
    "base_plus_dense_disagreement": (0, 1, 5, 6),
    "full": tuple(range(len(FEATURE_NAMES))),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether raw-stereo internal evidence predicts P8 "
            "boundary compression beyond P8 gradient and image texture."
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
    parser.add_argument("--tag", default="within3_balanced_20261221")
    parser.add_argument("--arm", default="ace02")
    parser.add_argument("--seed", default="20261219")
    parser.add_argument(
        "--manifest-name",
        default="test_eval_valid.jsonl",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=("canyon1", "canyon2", "rock_garden2"),
    )
    parser.add_argument("--frames-per-scene", type=int, default=16)
    parser.add_argument("--pixels-per-frame", type=int, default=1000)
    parser.add_argument("--p8-height", type=int, default=320)
    parser.add_argument("--p8-width", type=int, default=640)
    parser.add_argument("--raw-height", type=int, default=360)
    parser.add_argument("--raw-width", type=int, default=640)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_p8_model(
    path: Path,
    device: torch.device,
) -> DualDepthNet:
    checkpoint = torch.load(path, map_location=device)
    model = DualDepthNet(
        zero_init_gate=True,
        physical_geometry=False,
        fusion_scales=(0, 1, 2, 3),
    ).to(device)
    model.load_state_dict(checkpoint["depth"])
    model.eval()
    return model


def sobel_magnitude(
    value: np.ndarray,
    log_input: bool,
) -> np.ndarray:
    array = (
        np.log(np.maximum(value.astype(np.float32), 1e-6))
        if log_input
        else value.astype(np.float32)
    )
    gx = cv2.Sobel(array, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(array, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def sobel_components(
    depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    log_depth = np.log(
        np.maximum(depth.astype(np.float32), 1e-6)
    )
    gx = cv2.Sobel(log_depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_depth, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy, np.sqrt(gx * gx + gy * gy)


def aligned_retention(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
) -> np.ndarray:
    pred_gx, pred_gy, _ = sobel_components(pred_depth)
    gt_gx, gt_gy, gt_mag = sobel_components(gt_depth)
    projection = (
        pred_gx * gt_gx + pred_gy * gt_gy
    ) / np.maximum(gt_mag * gt_mag, 1e-8)
    return np.clip(projection, 0.0, 5.0)


def rank_within_mask(
    values: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    selected = values[mask]
    ranks = np.zeros(values.shape, dtype=np.float32)
    if len(selected) <= 1:
        ranks[mask] = 0.5
        return ranks
    ordered = rankdata(selected, method="average")
    ranks[mask] = (
        (ordered - 1.0) / (len(selected) - 1.0)
    ).astype(np.float32)
    return ranks


def roc_auc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float | None:
    labels = labels.astype(bool)
    positive = int(labels.sum())
    negative = int((~labels).sum())
    if positive == 0 or negative == 0:
        return None
    ranks = rankdata(scores, method="average")
    return float(
        (
            ranks[labels].sum()
            - positive * (positive + 1) / 2.0
        )
        / (positive * negative)
    )


def evaluate_cross_scene(
    frames: list[dict],
    scenes: list[str],
    feature_indices: tuple[int, ...],
) -> dict[str, dict[str, float | int | None]]:
    results = {}
    for heldout in scenes:
        train_frames = [
            frame for frame in frames
            if frame["scene"] != heldout
        ]
        test_frames = [
            frame for frame in frames
            if frame["scene"] == heldout
        ]
        if not train_frames or not test_frames:
            continue
        x_train = np.concatenate(
            [
                frame["features"][:, feature_indices]
                for frame in train_frames
            ],
            axis=0,
        )
        y_train = np.concatenate(
            [frame["label"] for frame in train_frames],
            axis=0,
        )
        center = x_train.mean(axis=0)
        scale = x_train.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        normalized = (x_train - center) / scale
        y = y_train.astype(np.float64)
        count, dimension = normalized.shape

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            weights = theta[:dimension]
            bias = theta[dimension]
            logits = normalized @ weights + bias
            loss = float(
                np.mean(
                    np.logaddexp(0.0, logits) - y * logits
                )
                + 0.5 * 1e-2 * np.dot(weights, weights)
            )
            residual = (expit(logits) - y) / count
            gradient_w = normalized.T @ residual + 1e-2 * weights
            gradient_b = np.asarray(
                [residual.sum()],
                dtype=np.float64,
            )
            return loss, np.concatenate(
                [gradient_w, gradient_b]
            )

        fitted = minimize(
            objective,
            np.zeros(dimension + 1, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 120},
        ).x
        weights = fitted[:dimension]
        bias = fitted[dimension]
        frame_aurocs = []
        pooled_labels = []
        pooled_scores = []
        for frame in test_frames:
            x_test = frame["features"][:, feature_indices]
            logits = ((x_test - center) / scale) @ weights + bias
            value = roc_auc(frame["label"], logits)
            if value is not None:
                frame_aurocs.append(value)
            pooled_labels.append(frame["label"])
            pooled_scores.append(logits)
        pooled_auc = roc_auc(
            np.concatenate(pooled_labels),
            np.concatenate(pooled_scores),
        )
        results[heldout] = {
            "frame_macro_auroc": (
                float(np.mean(frame_aurocs))
                if frame_aurocs
                else None
            ),
            "pooled_auroc": pooled_auc,
            "frames": len(frame_aurocs),
        }
    return results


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
        args.root
        / "calibration"
        / "dive1_2025_recalc.yaml"
    )
    raw_left_k_np = scaled_camera_matrix(
        calibration.left_k,
        calibration.width,
        calibration.height,
        args.raw_width,
        args.raw_height,
    )
    raw_right_k_np = scaled_camera_matrix(
        calibration.right_k,
        calibration.width,
        calibration.height,
        args.raw_width,
        args.raw_height,
    )
    transform_np = np.asarray(
        calibration.stereo_t_c1_c2,
        dtype=np.float64,
    ).copy()
    transform_np[:3, 3] /= 1000.0
    raw_left_k = (
        torch.from_numpy(raw_left_k_np[None])
        .float()
        .to(device)
    )
    raw_right_k = (
        torch.from_numpy(raw_right_k_np[None])
        .float()
        .to(device)
    )
    transform = (
        torch.from_numpy(transform_np[None])
        .float()
        .to(device)
    )
    inverse_transform = torch.linalg.inv(transform)
    zero_distortion = torch.zeros(
        (1, 4),
        device=device,
        dtype=torch.float32,
    )
    p8_left_k_np = scaled_camera_matrix(
        calibration.left_k,
        calibration.width,
        calibration.height,
        args.p8_width,
        args.p8_height,
    )
    p8_right_k_np = scaled_camera_matrix(
        calibration.right_k,
        calibration.width,
        calibration.height,
        args.p8_width,
        args.p8_height,
    )

    raw_checkpoint = (
        args.project_root
        / "runs/RAW_WITHIN3"
        / args.tag
        / args.arm
        / f"seed{args.seed}/best.pt"
    )
    raw_model = load_matcher(raw_checkpoint, device)

    manifest = (
        args.project_root
        / "manifests_protocols/within3_temporal"
        / args.manifest_name
    )
    all_rows = read_jsonl(manifest)
    grouped_rows = {}
    for scene in args.scenes:
        rows = [
            row
            for row in all_rows
            if str(row.get("scene")) == scene
        ]
        grouped_rows[scene] = evenly_spaced_rows(
            rows,
            args.frames_per_scene,
        )

    p8_models = {}
    with torch.no_grad():
        for scene in args.scenes:
            fold = SCENE_TO_FOLD[scene]
            p8_models[fold] = load_p8_model(
                (
                    args.project_root
                    / "runs/P8_TEMPORAL_TRACKS_FIXED"
                    / f"fold{fold}/p8_temporal/best.pt"
                ),
                device,
            )

        frame_records = {
            "all_boundary": [],
            "visible_boundary": [],
        }
        for scene in args.scenes:
            fold = SCENE_TO_FOLD[scene]
            model_p8 = p8_models[fold]
            for row_index, row in enumerate(
                grouped_rows[scene]
            ):
                image_path = args.root / row["image"]
                depth_path = args.root / row["depth"]
                right_depth_path = raw_right_depth_path(
                    args.root,
                    str(row["depth"]),
                )
                if not right_depth_path.exists():
                    continue

                p8_image = load_rgb(
                    image_path,
                    args.p8_height,
                    args.p8_width,
                )
                gt_p8 = load_depth(
                    depth_path,
                    args.p8_height,
                    args.p8_width,
                )[0].numpy()
                prediction = disparity_to_depth(
                    model_p8(
                        p8_image[None].to(device)
                    )[0]
                )[0, 0].cpu().numpy()
                p8_valid = (
                    np.isfinite(gt_p8)
                    & np.isfinite(prediction)
                    & (gt_p8 > 0)
                    & (prediction > 0)
                )
                if int(p8_valid.sum()) < 1000:
                    continue
                p8_scale = float(
                    np.median(
                        gt_p8[p8_valid]
                        / prediction[p8_valid]
                    )
                )
                p8_scaled = prediction * p8_scale

                gt_left_vis = undistort_then_resize_depth(
                    tifffile.imread(
                        str(depth_path)
                    ).astype(np.float32),
                    calibration.left_k,
                    calibration.left_dist,
                    args.raw_width,
                    args.raw_height,
                )
                gt_right_vis = undistort_then_resize_depth(
                    tifffile.imread(
                        str(right_depth_path)
                    ).astype(np.float32),
                    calibration.right_k,
                    calibration.right_dist,
                    args.raw_width,
                    args.raw_height,
                )
                visibility_raw = visibility_masks(
                    gt_left_vis,
                    gt_right_vis,
                    raw_left_k_np.astype(np.float32),
                    raw_right_k_np.astype(np.float32),
                    transform_np,
                )
                visibility_p8 = {
                    key: cv2.resize(
                        value.astype(np.uint8),
                        (args.p8_width, args.p8_height),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                    for key, value in visibility_raw.items()
                }
                masks = clean_boundary_masks(
                    gt_p8,
                    visibility_p8,
                )

                left_raw, _ = read_raw_rgb(image_path)
                right_path = (
                    args.root
                    / str(row["image"]).replace(
                        "/imgs/LFT/",
                        "/imgs/RGT/",
                    ).replace(
                        "LFT_",
                        "RGT_",
                        1,
                    )
                )
                right_raw, _ = read_raw_rgb(right_path)
                left_image = normalize_independently(
                    undistort_then_resize(
                        left_raw,
                        calibration.left_k,
                        calibration.left_dist,
                        args.raw_width,
                        args.raw_height,
                    )
                )
                right_image = normalize_independently(
                    undistort_then_resize(
                        right_raw,
                        calibration.right_k,
                        calibration.right_dist,
                        args.raw_width,
                        args.raw_height,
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
                    raw_model.forward_bidirectional_features(
                        left_tensor,
                        right_tensor,
                        raw_left_k,
                        raw_right_k,
                        transform,
                        inverse_transform,
                    )
                )
                feature_height = output_lr["depth"].shape[-2]
                feature_width = output_lr["depth"].shape[-1]
                left_k_feature = raw_model._rescale_k(
                    raw_left_k,
                    args.raw_width,
                    args.raw_height,
                    feature_width,
                    feature_height,
                )
                right_k_feature = raw_model._rescale_k(
                    raw_right_k,
                    args.raw_width,
                    args.raw_height,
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
                cycle_error = torch.abs(
                    torch.log(
                        output_lr["depth"].clamp_min(1e-6)
                    )
                    - torch.log(
                        right_depth_in_left.clamp_min(1e-6)
                    )
                )
                cycle_error = torch.where(
                    valid_cycle > 0.5,
                    cycle_error,
                    torch.ones_like(cycle_error),
                )
                pmax_left = output_lr[
                    "probabilities"
                ].max(dim=1, keepdim=True).values
                pmax_right = output_rl[
                    "probabilities"
                ].max(dim=1, keepdim=True).values
                pmax_right_left, _ = warp_cross_camera(
                    pmax_right,
                    output_lr["depth"],
                    left_k_feature,
                    right_k_feature,
                    transform,
                    "radtan",
                    zero_distortion,
                    zero_distortion,
                )
                bilateral_pmax = torch.minimum(
                    pmax_left,
                    pmax_right_left,
                )

                def to_p8(tensor: torch.Tensor) -> np.ndarray:
                    return cv2.resize(
                        tensor[0, 0].cpu().numpy(),
                        (args.p8_width, args.p8_height),
                        interpolation=cv2.INTER_LINEAR,
                    )

                raw_depth = to_p8(output_lr["depth"])
                raw_entropy = to_p8(output_lr["entropy"])
                raw_pmax_map = to_p8(bilateral_pmax)
                raw_cycle_map = to_p8(cycle_error)

                common_valid = (
                    p8_valid
                    & np.isfinite(raw_depth)
                    & (raw_depth > 0)
                    & np.isfinite(raw_entropy)
                    & np.isfinite(raw_pmax_map)
                    & np.isfinite(raw_cycle_map)
                )
                if int(common_valid.sum()) < 1000:
                    continue
                raw_offset = float(
                    np.median(
                        np.log(p8_scaled[common_valid])
                        - np.log(raw_depth[common_valid])
                    )
                )
                raw_aligned = (
                    raw_depth * np.exp(raw_offset)
                )
                raw_disagreement = np.abs(
                    np.log(
                        np.maximum(raw_aligned, 1e-6)
                    )
                    - np.log(
                        np.maximum(p8_scaled, 1e-6)
                    )
                )
                raw_gradient = sobel_magnitude(
                    raw_aligned,
                    log_input=True,
                )
                p8_gradient = sobel_magnitude(
                    p8_scaled,
                    log_input=True,
                )
                rgb_float = (
                    p8_image.permute(1, 2, 0)
                    .cpu()
                    .numpy()
                    .mean(axis=2)
                    .astype(np.float32)
                )
                texture = sobel_magnitude(
                    rgb_float,
                    log_input=False,
                )
                feature_maps = (
                    p8_gradient,
                    texture,
                    raw_entropy,
                    raw_pmax_map,
                    raw_cycle_map,
                    raw_disagreement,
                    raw_gradient,
                )
                retention = aligned_retention(
                    p8_scaled,
                    gt_p8,
                )
                compressed = retention < 0.5
                group_masks = {
                    "visible_boundary": (
                        masks["visible_boundary"]
                        & common_valid
                    ),
                    "all_boundary": (
                        (
                            masks["visible_boundary"]
                            | masks["occluded_boundary"]
                        )
                        & common_valid
                    ),
                }
                for group_name, group_mask in group_masks.items():
                    finite_all = group_mask.copy()
                    for feature_map in feature_maps:
                        finite_all &= np.isfinite(feature_map)
                    indices = np.flatnonzero(finite_all)
                    if len(indices) < 20:
                        continue
                    ranked = np.stack(
                        [
                            rank_within_mask(
                                feature_map,
                                finite_all,
                            )[finite_all]
                            for feature_map in feature_maps
                        ],
                        axis=1,
                    )
                    labels = compressed[finite_all]
                    positive = np.flatnonzero(labels)
                    negative = np.flatnonzero(~labels)
                    if len(positive) < 5 or len(negative) < 5:
                        continue
                    half = max(
                        1,
                        args.pixels_per_frame // 2,
                    )
                    rng = np.random.default_rng(
                        1000003
                        + fold * 1000
                        + row_index
                    )
                    chosen_positive = rng.choice(
                        positive,
                        size=min(half, len(positive)),
                        replace=False,
                    )
                    chosen_negative = rng.choice(
                        negative,
                        size=min(half, len(negative)),
                        replace=False,
                    )
                    chosen = np.concatenate(
                        [chosen_positive, chosen_negative]
                    )
                    frame_records[group_name].append(
                        {
                            "scene": scene,
                            "fold": fold,
                            "image": str(row["image"]),
                            "features": ranked[chosen],
                            "label": labels[chosen],
                            "boundary_pixels": int(
                                finite_all.sum()
                            ),
                        }
                    )

    report = {
        "protocol": {
            "raw_checkpoint": str(raw_checkpoint),
            "manifest": str(manifest),
            "scenes": list(args.scenes),
            "frames_per_scene": int(args.frames_per_scene),
            "pixels_per_frame": int(
                args.pixels_per_frame
            ),
            "feature_names": list(FEATURE_NAMES),
            "feature_sets": {
                key: [
                    FEATURE_NAMES[index]
                    for index in indices
                ]
                for key, indices in FEATURE_SETS.items()
            },
            "target": "P8 directional retention < 0.5 on GT boundary",
            "p8_resolution": [
                args.p8_height,
                args.p8_width,
            ],
            "raw_resolution": [
                args.raw_height,
                args.raw_width,
            ],
        },
        "groups": {},
    }
    for group_name, frames in frame_records.items():
        if not frames:
            report["groups"][group_name] = {
                "frames": 0,
                "models": {},
            }
            continue
        models = {}
        for set_name, indices in FEATURE_SETS.items():
            per_scene = evaluate_cross_scene(
                frames,
                list(args.scenes),
                indices,
            )
            frame_values = [
                float(value["frame_macro_auroc"])
                for value in per_scene.values()
                if value["frame_macro_auroc"] is not None
            ]
            models[set_name] = {
                "per_scene": per_scene,
                "macro_frame_auroc": (
                    float(np.mean(frame_values))
                    if frame_values
                    else None
                ),
            }
        base_macro = models["base"]["macro_frame_auroc"]
        for set_name, value in models.items():
            macro = value["macro_frame_auroc"]
            value["delta_vs_base"] = (
                float(macro - base_macro)
                if (
                    macro is not None
                    and base_macro is not None
                )
                else None
            )
        report["groups"][group_name] = {
            "frames": len(frames),
            "boundary_pixels": int(
                sum(
                    frame["boundary_pixels"]
                    for frame in frames
                )
            ),
            "models": models,
        }
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

