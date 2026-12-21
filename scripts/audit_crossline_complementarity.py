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
from scipy.stats import pearsonr, spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arc_depth.calibration import load_flsea_calibration  # noqa: E402
from arc_depth.dual_depth import DualDepthNet  # noqa: E402
from arc_depth.independent_geometry import evenly_spaced_rows  # noqa: E402
from arc_depth.mono import DepthNet, disparity_to_depth  # noqa: E402
from arc_depth.p1_data import load_depth, load_rgb  # noqa: E402
from arc_depth.raw_stereo import (  # noqa: E402
    normalize_independently,
    read_raw_rgb,
    undistort_then_resize,
    undistort_then_resize_depth,
)
from audit_bidirectional_visibility import (  # noqa: E402
    clean_boundary_masks,
    load_matcher,
)
from audit_stereo_visibility_boundary import (  # noqa: E402
    scaled_camera_matrix,
    visibility_masks,
)
from train_raw_separate_stereo_matcher import (  # noqa: E402
    prepare_raw_frames,
    raw_right_depth_path,
    read_jsonl,
)


SCENE_TO_FOLD = {
    "canyon1": 3,
    "canyon2": 0,
    "rock_garden2": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-training cross-line complementarity audit between "
            "old P8/HUPF/AGDD checkpoints and current raw stereo matchers."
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
    parser.add_argument(
        "--current-arms",
        nargs="+",
        default=("baseline", "ace02"),
    )
    parser.add_argument("--current-seed", default="20261219")
    parser.add_argument(
        "--old-models",
        nargs="+",
        default=("hupf", "p8", "agdd_grad"),
    )
    parser.add_argument(
        "--manifest-name",
        default="test_eval_valid.jsonl",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=("canyon1", "canyon2", "rock_garden2"),
    )
    parser.add_argument("--frames-per-scene", type=int, default=32)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--old-height", type=int, default=320)
    parser.add_argument("--old-width", type=int, default=640)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=(0.25, 0.5, 0.75),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_old_model(
    kind: str,
    path: Path,
    device: torch.device,
) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device)
    if kind == "hupf":
        model = DepthNet().to(device)
    elif kind in ("p8", "agdd_grad"):
        model = DualDepthNet(
            zero_init_gate=True,
            physical_geometry=False,
            fusion_scales=(0, 1, 2, 3),
        ).to(device)
    else:
        raise ValueError(f"unsupported old model: {kind}")
    model.load_state_dict(checkpoint["depth"])
    model.eval()
    return model


def old_checkpoint_paths(
    project_root: Path,
    kind: str,
    fold: int,
) -> Path:
    if kind == "hupf":
        return (
            project_root
            / "runs/fourfold_hupf_learn"
            / f"fold{fold}"
            / "HUPF_LEARN_seed20261113/best.pt"
        )
    if kind == "p8":
        return (
            project_root
            / "runs/P8_TEMPORAL_TRACKS_FIXED"
            / f"fold{fold}/p8_temporal/best.pt"
        )
    if kind == "agdd_grad":
        if fold == 2:
            return (
                project_root
                / "runs/AGDD_ADDON/grad_common_f2_hupf15"
                / "fold2/seed20261113/best.pt"
            )
        return (
            project_root
            / "runs/AGDD_ADDON/grad_common_hupf15"
            / f"fold{fold}/seed20261113/best.pt"
        )
    raise ValueError(kind)


def old_to_common_maps(
    calibration,
    common_width: int,
    common_height: int,
    old_width: int,
    old_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    map_x_native, map_y_native = cv2.initUndistortRectifyMap(
        np.asarray(calibration.left_k, dtype=np.float64),
        np.asarray(calibration.left_dist, dtype=np.float64),
        None,
        np.asarray(calibration.left_k, dtype=np.float64),
        (calibration.width, calibration.height),
        cv2.CV_32FC1,
    )
    x_out, y_out = np.meshgrid(
        np.arange(common_width, dtype=np.float32),
        np.arange(common_height, dtype=np.float32),
    )
    x_undist = (
        (x_out + 0.5)
        * float(calibration.width)
        / float(common_width)
        - 0.5
    ).astype(np.float32)
    y_undist = (
        (y_out + 0.5)
        * float(calibration.height)
        / float(common_height)
        - 0.5
    ).astype(np.float32)
    x_raw = cv2.remap(
        map_x_native,
        x_undist,
        y_undist,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=-1.0,
    )
    y_raw = cv2.remap(
        map_y_native,
        x_undist,
        y_undist,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=-1.0,
    )
    x_old = (
        (x_raw + 0.5) * float(old_width) / float(calibration.width)
        - 0.5
    ).astype(np.float32)
    y_old = (
        (y_raw + 0.5) * float(old_height) / float(calibration.height)
        - 0.5
    ).astype(np.float32)
    return x_old, y_old


def abs_rel(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
) -> float | None:
    if int(mask.sum()) < 20:
        return None
    return float(
        np.mean(np.abs(pred[mask] - gt[mask]) / gt[mask])
    )


def evaluate_depth(
    pred: np.ndarray,
    gt: np.ndarray,
    masks: dict[str, np.ndarray],
    valid_base: np.ndarray,
) -> tuple[dict[str, float | None], np.ndarray, np.ndarray, float | None]:
    valid = (
        valid_base
        & np.isfinite(pred)
        & (pred > 0)
    )
    if int(valid.sum()) < 100:
        return {}, valid, pred, None
    scale = float(
        np.median(gt[valid] / pred[valid])
    )
    scaled = pred * scale
    metrics = {
        "scaled_abs_rel": abs_rel(scaled, gt, valid),
        "visible_all_abs_rel": abs_rel(
            scaled,
            gt,
            masks["visible_all"] & valid,
        ),
        "occluded_all_abs_rel": abs_rel(
            scaled,
            gt,
            masks["occluded_all"] & valid,
        ),
        "projectable_abs_rel": abs_rel(
            scaled,
            gt,
            masks["projectable"] & valid,
        ),
        "visible_smooth_abs_rel": abs_rel(
            scaled,
            gt,
            masks["visible_nonboundary"] & valid,
        ),
        "visible_boundary_abs_rel": abs_rel(
            scaled,
            gt,
            masks["visible_boundary"] & valid,
        ),
        "occluded_boundary_abs_rel": abs_rel(
            scaled,
            gt,
            masks["occluded_boundary"] & valid,
        ),
    }
    return metrics, valid, scaled, scale


def mean_metric(
    rows: list[dict[str, float | None]],
    key: str,
) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None
    ]
    return float(np.mean(values)) if values else None


def summarize_rows(
    rows: list[dict[str, float | None]],
) -> dict[str, float | None]:
    return {
        key: mean_metric(rows, key)
        for key in (
            "scaled_abs_rel",
            "visible_all_abs_rel",
            "occluded_all_abs_rel",
            "projectable_abs_rel",
            "visible_smooth_abs_rel",
            "visible_boundary_abs_rel",
            "occluded_boundary_abs_rel",
        )
    }


def safe_corr(
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, float | None]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"pearson": None, "spearman": None}
    return {
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
    }


def gauss_align_old_to_current(
    old_depth: np.ndarray,
    current_depth: np.ndarray,
) -> np.ndarray:
    valid = (
        np.isfinite(old_depth)
        & np.isfinite(current_depth)
        & (old_depth > 0)
        & (current_depth > 0)
    )
    if int(valid.sum()) < 100:
        return np.zeros_like(old_depth, dtype=np.float32)
    offset = float(
        np.median(
            np.log(current_depth[valid])
            - np.log(old_depth[valid])
        )
    )
    aligned = np.zeros_like(old_depth, dtype=np.float32)
    aligned[old_depth > 0] = np.exp(
        np.log(old_depth[old_depth > 0]) + offset
    )
    return aligned


def build_sift_args(
    args: argparse.Namespace,
) -> argparse.Namespace:
    return argparse.Namespace(
        root=args.root,
        width=args.width,
        height=args.height,
        max_sift_features=4000,
        ratio=0.75,
        min_points=12,
        min_depth=0.5,
        max_depth=12.0,
        sampson_px=1.5,
        reprojection_px=1.5,
        soft_filter_scale=0.75,
        boundary_anchor_weight=2.0,
        boundary_neighbor_radius=48.0,
        boundary_depth_ratio=1.25,
        max_points=256,
        decouple_boundary_anchor_weight=False,
    )


def endpoint_arrays(
    depth_map: np.ndarray,
    sift_frame,
    left_k_np: np.ndarray,
    right_k_np: np.ndarray,
    transform_np: np.ndarray,
    align_to_sparse: bool,
) -> tuple[np.ndarray, np.ndarray]:
    points_left = np.asarray(sift_frame.points_left, dtype=np.float64)
    points_right = np.asarray(sift_frame.points_right, dtype=np.float64)
    if len(points_left) == 0:
        return np.asarray([]), np.asarray([])
    sampled = cv2.remap(
        depth_map.astype(np.float32),
        points_left[:, 0].reshape(-1, 1).astype(np.float32),
        points_left[:, 1].reshape(-1, 1).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    ).reshape(-1)
    valid = (
        np.isfinite(sampled)
        & (sampled > 0)
        & np.isfinite(points_left).all(axis=1)
        & np.isfinite(points_right).all(axis=1)
    )
    if align_to_sparse and sift_frame.depth_left is not None:
        sparse = np.asarray(
            sift_frame.depth_left,
            dtype=np.float64,
        )
        valid &= np.isfinite(sparse) & (sparse > 0)
        if int(valid.sum()) < 4:
            return np.asarray([]), np.asarray([])
        scale = float(
            np.median(
                sparse[valid] / sampled[valid]
            )
        )
        sampled = sampled * scale
    if int(valid.sum()) < 1:
        return np.asarray([]), np.asarray([])

    ones = np.ones(
        (len(points_left), 1),
        dtype=np.float64,
    )
    homogeneous = np.concatenate(
        [points_left, ones],
        axis=1,
    )
    rays = np.linalg.inv(left_k_np) @ homogeneous.T
    camera = rays.T * sampled[:, None]
    camera_h = np.concatenate(
        [camera, ones],
        axis=1,
    )
    source_camera = (
        transform_np @ camera_h.T
    ).T[:, :3]
    projected = (
        right_k_np @ source_camera.T
    ).T
    uv = (
        projected[:, :2]
        / np.maximum(projected[:, 2:3], 1e-8)
    )
    errors = np.linalg.norm(
        uv - points_right,
        axis=1,
    )
    valid &= (
        np.isfinite(errors)
        & (projected[:, 2] > 1e-8)
    )
    errors = errors[valid]
    if sift_frame.boundary_flags is not None:
        boundary = np.asarray(
            sift_frame.boundary_flags,
            dtype=bool,
        )[valid]
        boundary_errors = errors[boundary]
    else:
        boundary_errors = np.asarray([])
    return errors, boundary_errors


def append_endpoint(
    accumulator: dict[str, list[np.ndarray]],
    errors: np.ndarray,
    boundary_errors: np.ndarray,
) -> None:
    if len(errors):
        accumulator["all"].append(errors)
    if len(boundary_errors):
        accumulator["boundary"].append(boundary_errors)


def summarize_endpoint(
    accumulator: dict[str, list[np.ndarray]],
) -> dict[str, float | int | None]:
    all_errors = (
        np.concatenate(accumulator["all"])
        if accumulator["all"]
        else np.asarray([])
    )
    boundary_errors = (
        np.concatenate(accumulator["boundary"])
        if accumulator["boundary"]
        else np.asarray([])
    )
    return {
        "points": int(len(all_errors)),
        "endpoint_error_median_px": (
            float(np.median(all_errors))
            if len(all_errors)
            else None
        ),
        "endpoint_hit_at_2px": (
            float(np.mean(all_errors <= 2.0))
            if len(all_errors)
            else None
        ),
        "endpoint_hit_at_5px": (
            float(np.mean(all_errors <= 5.0))
            if len(all_errors)
            else None
        ),
        "boundary_points": int(len(boundary_errors)),
        "boundary_endpoint_error_median_px": (
            float(np.median(boundary_errors))
            if len(boundary_errors)
            else None
        ),
        "boundary_endpoint_hit_at_2px": (
            float(np.mean(boundary_errors <= 2.0))
            if len(boundary_errors)
            else None
        ),
        "boundary_endpoint_hit_at_5px": (
            float(np.mean(boundary_errors <= 5.0))
            if len(boundary_errors)
            else None
        ),
    }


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
    left_k_vis = left_k_np.astype(np.float32)
    right_k_vis = right_k_np.astype(np.float32)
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
    map_x_old, map_y_old = old_to_common_maps(
        calibration,
        args.width,
        args.height,
        args.old_width,
        args.old_height,
    )

    manifest = (
        args.project_root
        / "manifests_protocols/within3_temporal"
        / args.manifest_name
    )
    all_rows = read_jsonl(manifest)
    current_models = {}
    for arm in args.current_arms:
        path = (
            args.project_root
            / "runs/RAW_WITHIN3"
            / args.tag
            / arm
            / f"seed{args.current_seed}/best.pt"
        )
        if not path.exists():
            raise FileNotFoundError(str(path))
        current_models[arm] = (
            load_matcher(path, device),
            path,
        )

    report = {
        "protocol": {
            "manifest": str(manifest),
            "tag": args.tag,
            "current_arms": list(args.current_arms),
            "current_seed": str(args.current_seed),
            "old_models": list(args.old_models),
            "scenes": list(args.scenes),
            "frames_per_scene": int(args.frames_per_scene),
            "common_size": [args.height, args.width],
            "old_size": [args.old_height, args.old_width],
            "alphas": list(args.alphas),
            "old_scene_to_fold": SCENE_TO_FOLD,
        },
        "scenes": {},
    }

    with torch.no_grad():
        for scene in args.scenes:
            fold = SCENE_TO_FOLD[scene]
            rows = [
                row for row in all_rows
                if str(row.get("scene")) == scene
            ]
            selected = evenly_spaced_rows(
                rows,
                args.frames_per_scene,
            )
            sift_args = build_sift_args(args)
            sift_frames = prepare_raw_frames(
                selected,
                sift_args,
                calibration,
                left_k_np,
                right_k_np,
                transform_np,
                include_gt=True,
            )
            sift_by_image_key = {
                frame.image_key: frame
                for frame in sift_frames
            }
            old_models = {
                kind: (
                    load_old_model(
                        kind,
                        old_checkpoint_paths(
                            args.project_root,
                            kind,
                            fold,
                        ),
                        device,
                    ),
                    old_checkpoint_paths(
                        args.project_root,
                        kind,
                        fold,
                    ),
                )
                for kind in args.old_models
            }
            old_common_rows = {
                kind: [] for kind in args.old_models
            }
            old_native_rows = {
                kind: [] for kind in args.old_models
            }
            current_rows = {
                arm: [] for arm in args.current_arms
            }
            pair_rows = {
                (kind, arm): []
                for kind in args.old_models
                for arm in args.current_arms
            }
            fusion_rows = {
                (kind, arm, alpha): []
                for kind in args.old_models
                for arm in args.current_arms
                for alpha in args.alphas
            }
            old_endpoint = {
                kind: {"all": [], "boundary": []}
                for kind in args.old_models
            }
            current_endpoint = {
                arm: {"all": [], "boundary": []}
                for arm in args.current_arms
            }
            fusion_endpoint = {
                (kind, arm, alpha): {
                    "all": [],
                    "boundary": [],
                }
                for kind in args.old_models
                for arm in args.current_arms
                for alpha in args.alphas
            }

            for record in selected:
                image_path = args.root / record["image"]
                left_raw, _ = read_raw_rgb(image_path)
                right_raw, _ = read_raw_rgb(
                    args.root
                    / record["image"].replace(
                        "/imgs/LFT/",
                        "/imgs/RGT/",
                    ).replace(
                        "LFT_",
                        "RGT_",
                        1,
                    )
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
                left_tensor = torch.from_numpy(
                    left_image.transpose(2, 0, 1)
                ).float().unsqueeze(0).to(device)
                right_tensor = torch.from_numpy(
                    right_image.transpose(2, 0, 1)
                ).float().unsqueeze(0).to(device)

                gt = undistort_then_resize_depth(
                    tifffile.imread(
                        str(args.root / record["depth"])
                    ).astype(np.float32),
                    calibration.left_k,
                    calibration.left_dist,
                    args.width,
                    args.height,
                )
                right_gt_path = raw_right_depth_path(
                    args.root,
                    str(record["depth"]),
                )
                if not right_gt_path.exists():
                    continue
                gt_right = undistort_then_resize_depth(
                    tifffile.imread(
                        str(right_gt_path)
                    ).astype(np.float32),
                    calibration.right_k,
                    calibration.right_dist,
                    args.width,
                    args.height,
                )
                valid_base = (
                    np.isfinite(gt)
                    & (gt > 0)
                    & np.isfinite(gt_right)
                    & (gt_right > 0)
                )
                if int(valid_base.sum()) < 100:
                    continue
                visibility = visibility_masks(
                    gt,
                    gt_right,
                    left_k_vis,
                    right_k_vis,
                    transform_np,
                )
                masks = clean_boundary_masks(gt, visibility)
                masks["projectable"] = (
                    valid_base & ~visibility["out_of_view"]
                )

                current_predictions = {}
                for arm, (model, _) in current_models.items():
                    output = model(
                        left_tensor,
                        right_tensor,
                        left_k,
                        right_k,
                        transform,
                    )
                    depth_full = F.interpolate(
                        output["depth"],
                        size=(args.height, args.width),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].cpu().numpy()
                    current_predictions[arm] = depth_full
                    metrics, _, _, _ = evaluate_depth(
                        depth_full,
                        gt,
                        masks,
                        valid_base,
                    )
                    if metrics:
                        current_rows[arm].append(metrics)
                    sift_frame = sift_by_image_key.get(
                        str(record["image"])
                    )
                    if sift_frame is not None:
                        errors, boundary_errors = endpoint_arrays(
                            depth_full,
                            sift_frame,
                            left_k_np,
                            right_k_np,
                            transform_np,
                            align_to_sparse=False,
                        )
                        append_endpoint(
                            current_endpoint[arm],
                            errors,
                            boundary_errors,
                        )

                old_input = load_rgb(
                    image_path,
                    args.old_height,
                    args.old_width,
                ).unsqueeze(0).to(device)
                native_gt = load_depth(
                    args.root / record["depth"],
                    args.old_height,
                    args.old_width,
                )[0].numpy()
                for kind, (model, _) in old_models.items():
                    disparity = model(old_input)[0]
                    old_depth_native = (
                        disparity_to_depth(disparity)[0, 0]
                        .cpu().numpy()
                    )
                    native_valid = (
                        np.isfinite(native_gt)
                        & (native_gt > 0)
                        & np.isfinite(old_depth_native)
                        & (old_depth_native > 5e-5)
                    )
                    if int(native_valid.sum()) >= 100:
                        native_scale = np.median(
                            native_gt[native_valid]
                            / old_depth_native[native_valid]
                        )
                        native_scaled = (
                            old_depth_native * native_scale
                        )
                        old_native_rows[kind].append(
                            abs_rel(
                                native_scaled,
                                native_gt,
                                native_valid,
                            )
                        )
                    else:
                        old_native_rows[kind].append(None)

                    old_common = cv2.remap(
                        old_depth_native.astype(np.float32),
                        map_x_old,
                        map_y_old,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                    metrics, _, _, _ = evaluate_depth(
                        old_common,
                        gt,
                        masks,
                        valid_base,
                    )
                    if metrics:
                        old_common_rows[kind].append(metrics)
                    if sift_frame is not None:
                        errors, boundary_errors = endpoint_arrays(
                            old_common,
                            sift_frame,
                            left_k_np,
                            right_k_np,
                            transform_np,
                            align_to_sparse=True,
                        )
                        append_endpoint(
                            old_endpoint[kind],
                            errors,
                            boundary_errors,
                        )

                    for arm in args.current_arms:
                        current_depth = current_predictions[arm]
                        old_aligned = gauss_align_old_to_current(
                            old_common,
                            current_depth,
                        )
                        pair_metrics, _, _, _ = evaluate_depth(
                            old_common,
                            gt,
                            masks,
                            valid_base & (current_depth > 0),
                        )
                        if pair_metrics:
                            pair_rows[(kind, arm)].append(
                                pair_metrics
                            )
                        for alpha in args.alphas:
                            blend_valid = (
                                valid_base
                                & (current_depth > 0)
                                & (old_aligned > 0)
                            )
                            fused = np.zeros_like(
                                current_depth,
                                dtype=np.float32,
                            )
                            fused[blend_valid] = np.exp(
                                (1.0 - alpha)
                                * np.log(current_depth[blend_valid])
                                + alpha
                                * np.log(old_aligned[blend_valid])
                            )
                            fused_metrics, _, _, _ = evaluate_depth(
                                fused,
                                gt,
                                masks,
                                blend_valid,
                            )
                            if fused_metrics:
                                fusion_rows[
                                    (kind, arm, alpha)
                                ].append(fused_metrics)
                                if sift_frame is not None:
                                    (
                                        errors,
                                        boundary_errors,
                                    ) = endpoint_arrays(
                                        fused,
                                        sift_frame,
                                        left_k_np,
                                        right_k_np,
                                        transform_np,
                                        align_to_sparse=False,
                                    )
                                    append_endpoint(
                                        fusion_endpoint[
                                            (kind, arm, alpha)
                                        ],
                                        errors,
                                        boundary_errors,
                                    )

            scene_report = {
                "scene": scene,
                "fold": fold,
                "selected_frames": len(selected),
                "old_models": {},
                "current_models": {},
                "pairs": {},
                "endpoint": {
                    "old_models": {},
                    "current_models": {},
                    "fusion": {},
                },
            }
            for kind in args.old_models:
                native_values = [
                    value
                    for value in old_native_rows[kind]
                    if value is not None
                ]
                scene_report["old_models"][kind] = {
                    "native_scaled_abs_rel": (
                        float(np.mean(native_values))
                        if native_values
                        else None
                    ),
                    "common": summarize_rows(
                        old_common_rows[kind]
                    ),
                    "common_frames": len(old_common_rows[kind]),
                }
                scene_report["endpoint"]["old_models"][
                    kind
                ] = summarize_endpoint(
                    old_endpoint[kind]
                )
            for arm in args.current_arms:
                scene_report["current_models"][arm] = {
                    "common": summarize_rows(current_rows[arm]),
                    "common_frames": len(current_rows[arm]),
                }
                scene_report["endpoint"]["current_models"][
                    arm
                ] = summarize_endpoint(
                    current_endpoint[arm]
                )
            for kind in args.old_models:
                for arm in args.current_arms:
                    pair = pair_rows[(kind, arm)]
                    current_abs = [
                        row["scaled_abs_rel"]
                        for row in current_rows[arm]
                        if row.get("scaled_abs_rel") is not None
                    ]
                    old_abs = [
                        row["scaled_abs_rel"]
                        for row in pair
                        if row.get("scaled_abs_rel") is not None
                    ]
                    n = min(len(current_abs), len(old_abs))
                    corr = (
                        safe_corr(
                            np.asarray(current_abs[:n]),
                            np.asarray(old_abs[:n]),
                        )
                        if n >= 3
                        else {"pearson": None, "spearman": None}
                    )
                    oracle = (
                        [
                            min(float(a), float(b))
                            for a, b in zip(
                                current_abs[:n],
                                old_abs[:n],
                            )
                        ]
                    )
                    scene_report["pairs"][
                        f"{kind}__{arm}"
                    ] = {
                        "frame_absrel_correlation": corr,
                        "frame_oracle_scaled_abs_rel": (
                            float(np.mean(oracle))
                            if oracle
                            else None
                        ),
                        "fusion": {
                            str(alpha): summarize_rows(
                                fusion_rows[(kind, arm, alpha)]
                            )
                            for alpha in args.alphas
                        },
                    }
                    scene_report["endpoint"]["fusion"][
                        f"{kind}__{arm}"
                    ] = {
                        str(alpha): summarize_endpoint(
                            fusion_endpoint[
                                (kind, arm, alpha)
                            ]
                        )
                        for alpha in args.alphas
                    }
            report["scenes"][scene] = scene_report
            print(
                json.dumps(
                    {
                        "event": "scene_done",
                        "scene": scene,
                        "fold": fold,
                        "old_models": scene_report["old_models"],
                        "current_models": scene_report["current_models"],
                        "pairs": {
                            key: value["frame_absrel_correlation"]
                            for key, value in scene_report["pairs"].items()
                        },
                        "endpoint": scene_report["endpoint"],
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
