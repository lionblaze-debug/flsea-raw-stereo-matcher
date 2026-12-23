from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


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
    epipolar_distance,
    evenly_spaced_rows,
)
from arc_depth.mono import (
    census_error,
    photometric_error,
    smoothness_loss,
)
from arc_depth.raw_stereo import (
    normalize_independently,
    raw_right_path,
    read_raw_rgb,
    to_gray_uint8,
    undistort_then_resize,
    undistort_then_resize_depth,
)
from arc_depth.raw_stereo_matcher import SeparateStereoCostVolumeNet
from audit_raw_stereo_pairing import (
    fundamental_from_calibration,
    match_sift_with_margins,
    triangulation_residuals,
)
from audit_stereo_visibility_boundary import (
    scaled_camera_matrix,
    visibility_masks,
)
from train_stereo_costvolume_matcher import (
    boundary_mask,
    project_to_right,
    read_jsonl,
    sample_map,
    unique_target_records,
)
from train_stereo_dense_refiner import absolute_relative_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a from-scratch stereo matcher with independent raw "
            "left/right encoders and geometrically filtered SIFT anchors"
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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fold-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--val-scene",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--fusion-checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--fusion-mode",
        choices=("log_depth", "weight"),
        default="log_depth",
    )
    parser.add_argument(
        "--fusion-alpha",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--train-frames", type=int, default=256)
    parser.add_argument("--val-frames", type=int, default=32)
    parser.add_argument(
        "--val-manifest-name",
        default="val_eval.jsonl",
    )
    parser.add_argument(
        "--balanced-train-sampling",
        action="store_true",
        help=(
            "Sample the training target budget equally across scenes "
            "instead of proportionally to scene length"
        ),
    )
    parser.add_argument(
        "--balanced-val-sampling",
        action="store_true",
        help=(
            "Sample the validation budget equally across scenes "
            "instead of proportionally to scene length"
        ),
    )
    parser.add_argument("--max-points", type=int, default=256)
    parser.add_argument("--min-points", type=int, default=12)
    parser.add_argument("--max-sift-features", type=int, default=4000)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--sampson-px", type=float, default=1.5)
    parser.add_argument("--reprojection-px", type=float, default=1.5)
    parser.add_argument("--soft-filter-scale", type=float, default=0.75)
    parser.add_argument(
        "--boundary-anchor-weight",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--boundary-neighbor-radius",
        type=float,
        default=16.0,
    )
    parser.add_argument(
        "--boundary-depth-ratio",
        type=float,
        default=1.25,
    )
    parser.add_argument("--min-depth", type=float, default=0.5)
    parser.add_argument("--max-depth", type=float, default=12.0)
    parser.add_argument("--num-depth-bins", type=int, default=64)
    parser.add_argument(
        "--input-mode",
        choices=("rgb", "rgb_census_contrast"),
        default="rgb",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--photo-weight", type=float, default=0.10)
    parser.add_argument("--census-weight", type=float, default=0.05)
    parser.add_argument("--lr-consistency-weight", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.005)
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument(
        "--anchor-ce-ratio",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--anchor-log-depth-ratio",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--dense-visibility-floor",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--decouple-boundary-anchor-weight",
        action="store_true",
    )
    parser.add_argument(
        "--contrastive-temperature",
        type=float,
        default=0.10,
    )
    parser.add_argument("--occlusion-temperature", type=float, default=0.25)
    parser.add_argument(
        "--pseudo-stereo-mix",
        type=float,
        default=0.0,
        help=(
            "Fraction of dense photometric/census feedback supplied "
            "by a pseudo-stereo source view; 0 disables it"
        ),
    )
    parser.add_argument(
        "--pseudo-fill-iterations",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--temporal-track-root",
        type=Path,
        default=None,
        help=(
            "Optional P8 temporal-track cache root used for "
            "training-only auxiliary supervision"
        ),
    )
    parser.add_argument(
        "--temporal-track-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--temporal-track-right-root",
        type=Path,
        default=None,
        help=(
            "Optional right-view track cache root for symmetric "
            "training-only hint supervision"
        ),
    )
    parser.add_argument(
        "--temporal-track-right-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--temporal-track-mode",
        choices=("real", "wrong_frame", "spatial_shuffle"),
        default="real",
    )
    parser.add_argument(
        "--temporal-track-warmup-steps",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--temporal-track-ramp-steps",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--temporal-track-min-points",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--max-temporal-track-points",
        type=int,
        default=512,
    )
    parser.add_argument("--shared-encoder", action="store_true")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


@dataclass
class RawStereoFrame:
    image_key: str
    left: np.ndarray
    right: np.ndarray
    points_left: np.ndarray
    points_right: np.ndarray
    depth_left: np.ndarray
    depth_right: np.ndarray
    weights: np.ndarray
    anchor_weights: np.ndarray
    boundary_flags: np.ndarray | None
    gt_depth: np.ndarray | None
    gt_right_depth: np.ndarray | None
    raw_matches: int
    boundary_anchors: int
    temporal_track_points: np.ndarray | None = None
    temporal_track_depth: np.ndarray | None = None
    temporal_track_weight: np.ndarray | None = None
    temporal_track_right_points: np.ndarray | None = None
    temporal_track_right_depth: np.ndarray | None = None
    temporal_track_right_weight: np.ndarray | None = None


class RawStereoDataset(Dataset):
    def __init__(
        self,
        frames: list[RawStereoFrame],
        max_points: int,
        max_temporal_track_points: int = 512,
    ) -> None:
        self.frames = frames
        self.max_points = int(max_points)
        self.max_temporal_track_points = int(
            max_temporal_track_points
        )

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        frame = self.frames[index]
        count = len(frame.points_left)
        points_left = torch.zeros(
            (self.max_points, 2),
            dtype=torch.float32,
        )
        points_right = torch.zeros_like(points_left)
        depth_left = torch.zeros(
            (self.max_points,),
            dtype=torch.float32,
        )
        depth_right = torch.zeros_like(depth_left)
        weights = torch.zeros_like(depth_left)
        anchor_weights = torch.zeros_like(depth_left)
        boundary = torch.zeros(
            (self.max_points,),
            dtype=torch.bool,
        )
        temporal_points = torch.zeros(
            (self.max_temporal_track_points, 2),
            dtype=torch.float32,
        )
        temporal_depth = torch.zeros(
            (self.max_temporal_track_points,),
            dtype=torch.float32,
        )
        temporal_weight = torch.zeros_like(temporal_depth)
        temporal_count = 0
        temporal_right_points = torch.zeros(
            (self.max_temporal_track_points, 2),
            dtype=torch.float32,
        )
        temporal_right_depth = torch.zeros(
            (self.max_temporal_track_points,),
            dtype=torch.float32,
        )
        temporal_right_weight = torch.zeros_like(
            temporal_right_depth
        )
        temporal_right_count = 0
        points_left[:count] = torch.from_numpy(
            frame.points_left.astype(np.float32)
        )
        points_right[:count] = torch.from_numpy(
            frame.points_right.astype(np.float32)
        )
        depth_left[:count] = torch.from_numpy(
            frame.depth_left.astype(np.float32)
        )
        depth_right[:count] = torch.from_numpy(
            frame.depth_right.astype(np.float32)
        )
        weights[:count] = torch.from_numpy(
            frame.weights.astype(np.float32)
        )
        anchor_weights[:count] = torch.from_numpy(
            frame.anchor_weights.astype(np.float32)
        )
        if frame.boundary_flags is not None:
            boundary[:count] = torch.from_numpy(
                frame.boundary_flags
            )
        if (
            frame.temporal_track_points is not None
            and frame.temporal_track_depth is not None
            and frame.temporal_track_weight is not None
        ):
            temporal_count = min(
                len(frame.temporal_track_points),
                self.max_temporal_track_points,
            )
            if temporal_count:
                temporal_points[:temporal_count] = (
                    torch.from_numpy(
                        frame.temporal_track_points[
                            :temporal_count
                        ].astype(np.float32)
                    )
                )
                temporal_depth[:temporal_count] = (
                    torch.from_numpy(
                        frame.temporal_track_depth[
                            :temporal_count
                        ].astype(np.float32)
                    )
                )
                temporal_weight[:temporal_count] = (
                    torch.from_numpy(
                        frame.temporal_track_weight[
                            :temporal_count
                        ].astype(np.float32)
                    )
                )
        if (
            frame.temporal_track_right_points is not None
            and frame.temporal_track_right_depth is not None
            and frame.temporal_track_right_weight is not None
        ):
            temporal_right_count = min(
                len(frame.temporal_track_right_points),
                self.max_temporal_track_points,
            )
            if temporal_right_count:
                temporal_right_points[:temporal_right_count] = (
                    torch.from_numpy(
                        frame.temporal_track_right_points[
                            :temporal_right_count
                        ].astype(np.float32)
                    )
                )
                temporal_right_depth[:temporal_right_count] = (
                    torch.from_numpy(
                        frame.temporal_track_right_depth[
                            :temporal_right_count
                        ].astype(np.float32)
                    )
                )
                temporal_right_weight[:temporal_right_count] = (
                    torch.from_numpy(
                        frame.temporal_track_right_weight[
                            :temporal_right_count
                        ].astype(np.float32)
                    )
                )
        output = {
            "left": torch.from_numpy(
                frame.left.transpose(2, 0, 1)
            ).float(),
            "right": torch.from_numpy(
                frame.right.transpose(2, 0, 1)
            ).float(),
            "points_left": points_left,
            "points_right": points_right,
            "depth_left": depth_left,
            "depth_right": depth_right,
            "depth": depth_left,
            "weight": weights,
            "anchor_weight": anchor_weights,
            "boundary": boundary,
            "temporal_track_points": temporal_points,
            "temporal_track_depth": temporal_depth,
            "temporal_track_weight": temporal_weight,
            "temporal_track_count": temporal_count,
            "temporal_track_right_points": temporal_right_points,
            "temporal_track_right_depth": temporal_right_depth,
            "temporal_track_right_weight": temporal_right_weight,
            "temporal_track_right_count": temporal_right_count,
            "count": count,
            "image_key": frame.image_key,
        }
        if frame.gt_depth is not None:
            output["gt_depth"] = torch.from_numpy(
                frame.gt_depth
            )[None]
        if frame.gt_right_depth is not None:
            output["gt_right_depth"] = torch.from_numpy(
                frame.gt_right_depth
            )[None]
        return output


def collate_raw_frames(batch: list[dict]) -> dict:
    output = {}
    for key in batch[0]:
        if key == "image_key":
            output[key] = [item[key] for item in batch]
        elif key in (
            "count",
            "temporal_track_count",
            "temporal_track_right_count",
        ):
            output[key] = torch.tensor(
                [int(item[key]) for item in batch],
                dtype=torch.long,
            )
        else:
            output[key] = torch.stack(
                [item[key] for item in batch]
            )
    return output


def select_points(
    weights: np.ndarray,
    max_points: int,
) -> np.ndarray:
    count = len(weights)
    if count <= max_points:
        return np.arange(count, dtype=np.int64)
    reliable = min(
        max_points,
        max(1, int(round(0.70 * max_points))),
    )
    order = np.argsort(-weights)
    chosen = list(order[:reliable])
    chosen_set = set(int(index) for index in chosen)
    remaining = [
        int(index)
        for index in order
        if int(index) not in chosen_set
    ]
    needed = max_points - len(chosen)
    if needed > 0 and remaining:
        positions = np.linspace(
            0,
            len(remaining) - 1,
            min(needed, len(remaining)),
        ).astype(np.int64)
        chosen.extend(remaining[position] for position in positions)
    return np.asarray(chosen, dtype=np.int64)


def identify_boundary_anchors(
    points: np.ndarray,
    depths: np.ndarray,
    radius_px: float,
    depth_ratio: float,
) -> np.ndarray:
    count = len(points)
    flags = np.zeros(count, dtype=bool)
    if count < 2 or radius_px <= 0:
        return flags
    coordinates = points.astype(np.float64)
    depth_values = np.maximum(
        depths.astype(np.float64),
        1e-6,
    )
    log_depth = np.log(depth_values)
    threshold = np.log(
        max(float(depth_ratio), 1.0 + 1e-6)
    )
    for index in range(count):
        distances = np.linalg.norm(
            coordinates - coordinates[index],
            axis=1,
        )
        neighbors = (
            (distances > 1e-6)
            & (distances <= radius_px)
        )
        if not neighbors.any():
            continue
        if np.any(
            np.abs(
                log_depth[neighbors] - log_depth[index]
            )
            >= threshold
        ):
            flags[index] = True
    return flags


def raw_right_depth_path(
    root: Path,
    left_relative: str,
) -> Path:
    relative = left_relative.replace(
        "/depth/LFT/",
        "/depth/RGT/",
    )
    path = Path(relative)
    name = path.name.replace("LFT_", "RGT_", 1)
    return root / path.with_name(name)


def prepare_raw_frames(
    records: list[dict],
    args: argparse.Namespace,
    calibration,
    left_k: np.ndarray,
    right_k: np.ndarray,
    transform_meters: np.ndarray,
    include_gt: bool,
) -> list[RawStereoFrame]:
    fundamental = fundamental_from_calibration(
        left_k,
        right_k,
        transform_meters,
    )
    frames = []
    for record_index, record in enumerate(records):
        image_key = str(
            record.get("image", record.get("target_image"))
        )
        left_path = args.root / image_key
        right_path = raw_right_path(args.root, image_key)
        if not right_path.exists():
            continue
        left_raw, _ = read_raw_rgb(left_path)
        right_raw, _ = read_raw_rgb(right_path)
        if left_raw.shape != right_raw.shape:
            raise ValueError(
                f"left/right shape mismatch for {image_key}"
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
        matches = match_sift_with_margins(
            to_gray_uint8(left_image),
            to_gray_uint8(right_image),
            args.max_sift_features,
            args.ratio,
        )
        matched_points_left = matches["points_left"]
        matched_points_right = matches["points_right"]
        raw_matches = len(matched_points_left)
        points_left = np.empty((0, 2), dtype=np.float64)
        points_right = np.empty((0, 2), dtype=np.float64)
        depth_left = np.empty((0,), dtype=np.float64)
        depth_right = np.empty((0,), dtype=np.float64)
        weights = np.empty((0,), dtype=np.float32)
        anchor_weights = np.empty((0,), dtype=np.float32)
        boundary_anchor_flags = np.empty(
            (0,),
            dtype=bool,
        )
        selected = np.empty((0,), dtype=np.int64)
        if raw_matches >= args.min_points:
            sampson = epipolar_distance(
                fundamental,
                matched_points_left,
                matched_points_right,
            )
            residuals = triangulation_residuals(
                matched_points_left,
                matched_points_right,
                left_k,
                right_k,
                transform_meters,
            )
            depth_left_raw = residuals["depth_left"]
            depth_right_raw = residuals["depth_right"]
            error_left = residuals["error_left"]
            error_right = residuals["error_right"]
            hard_valid = (
                residuals["valid"]
                & (depth_left_raw >= args.min_depth)
                & (depth_left_raw <= args.max_depth)
                & (depth_right_raw >= args.min_depth)
                & (depth_right_raw <= args.max_depth)
                & (sampson <= args.sampson_px)
                & (error_left <= args.reprojection_px)
                & (error_right <= args.reprojection_px)
            )
            if int(hard_valid.sum()) >= args.min_points:
                points_left = matched_points_left[
                    hard_valid
                ]
                points_right = matched_points_right[
                    hard_valid
                ]
                depth_left = depth_left_raw[hard_valid]
                depth_right = depth_right_raw[hard_valid]
                geometry_error = np.maximum(
                    sampson[hard_valid],
                    np.maximum(
                        error_left[hard_valid],
                        error_right[hard_valid],
                    ),
                )
                geometry_weights = np.clip(
                    np.exp(
                        -geometry_error
                        / max(
                            args.soft_filter_scale,
                            1e-6,
                        )
                    ),
                    0.05,
                    1.0,
                ).astype(np.float32)
                boundary_anchor_flags = (
                    identify_boundary_anchors(
                        points_left,
                        depth_left,
                        args.boundary_neighbor_radius,
                        args.boundary_depth_ratio,
                    )
                )
                boosted_anchor_weights = (
                    geometry_weights.copy()
                )
                boosted_anchor_weights[
                    boundary_anchor_flags
                ] *= max(
                    args.boundary_anchor_weight,
                    1.0,
                )
                decouple_boundary = bool(
                    getattr(
                        args,
                        "decouple_boundary_anchor_weight",
                        False,
                    )
                )
                if decouple_boundary:
                    weights = geometry_weights
                    anchor_weights = (
                        boosted_anchor_weights
                    )
                else:
                    weights = boosted_anchor_weights
                    anchor_weights = (
                        boosted_anchor_weights
                    )
                selected = select_points(
                    weights,
                    args.max_points,
                )
                points_left = points_left[selected]
                points_right = points_right[selected]
                depth_left = depth_left[selected]
                depth_right = depth_right[selected]
                weights = weights[selected]
                anchor_weights = anchor_weights[selected]
            elif not include_gt:
                continue
        elif not include_gt:
            continue
        boundary_flags = None
        gt_depth = None
        gt_right_depth = None
        temporal_track_points = np.empty(
            (0, 2),
            dtype=np.float32,
        )
        temporal_track_depth = np.empty((0,), dtype=np.float32)
        temporal_track_weight = np.empty((0,), dtype=np.float32)
        temporal_track_right_points = np.empty(
            (0, 2),
            dtype=np.float32,
        )
        temporal_track_right_depth = np.empty(
            (0,),
            dtype=np.float32,
        )
        temporal_track_right_weight = np.empty(
            (0,),
            dtype=np.float32,
        )
        temporal_track_root = getattr(
            args,
            "temporal_track_root",
            None,
        )
        temporal_track_enabled = (
            temporal_track_root is not None
            and float(
                getattr(args, "temporal_track_weight", 0.0)
            )
            > 0.0
        )
        if temporal_track_enabled:
            cache_image_key = image_key
            temporal_track_mode = str(
                getattr(
                    args,
                    "temporal_track_mode",
                    "real",
                )
            )
            if temporal_track_mode == "wrong_frame":
                current_scene = str(
                    record.get("scene", "")
                )
                for offset in range(1, len(records)):
                    candidate = records[
                        (record_index + offset) % len(records)
                    ]
                    if str(candidate.get("scene", "")) == current_scene:
                        cache_image_key = str(
                            candidate.get(
                                "image",
                                candidate.get("target_image"),
                            )
                        )
                        break
            cache_path = (
                Path(temporal_track_root)
                / Path(cache_image_key).with_suffix(".npz")
            )
            if cache_path.exists():
                with np.load(cache_path) as cache_data:
                    if (
                        "track_depth_map" in cache_data
                        and "track_weight_map" in cache_data
                    ):
                        track_depth_map = np.asarray(
                            cache_data["track_depth_map"],
                            dtype=np.float32,
                        )
                        track_weight_map = np.asarray(
                            cache_data["track_weight_map"],
                            dtype=np.float32,
                        )
                        cache_height, cache_width = (
                            track_depth_map.shape
                        )
                        ys, xs = np.nonzero(
                            np.isfinite(track_depth_map)
                            & (track_depth_map > 0)
                            & np.isfinite(track_weight_map)
                            & (track_weight_map > 0)
                        )
                        if len(xs):
                            weights_local = track_weight_map[
                                ys, xs
                            ]
                            max_track_points = int(
                                getattr(
                                    args,
                                    "max_temporal_track_points",
                                    512,
                                )
                            )
                            if len(xs) > max_track_points:
                                keep = np.argsort(
                                    weights_local
                                )[-max_track_points:]
                                xs = xs[keep]
                                ys = ys[keep]
                            temporal_track_points = np.stack(
                                [
                                    xs.astype(np.float32)
                                    * float(args.width)
                                    / float(cache_width),
                                    ys.astype(np.float32)
                                    * float(args.height)
                                    / float(cache_height),
                                ],
                                axis=1,
                            )
                            temporal_track_depth = (
                                track_depth_map[ys, xs].astype(
                                    np.float32
                                )
                            )
                            temporal_track_weight = (
                                track_weight_map[ys, xs].astype(
                                    np.float32
                                )
                            )
                            if (
                                temporal_track_mode
                                == "spatial_shuffle"
                                and len(temporal_track_depth) > 1
                            ):
                                seed_value = sum(
                                    (index + 1) * ord(character)
                                    for index, character in enumerate(
                                        image_key
                                    )
                                ) % (2**32 - 1)
                                permutation = np.random.default_rng(
                                    seed_value
                                ).permutation(
                                    len(temporal_track_depth)
                                )
                                temporal_track_depth = (
                                    temporal_track_depth[
                                        permutation
                                    ]
                                )
        temporal_track_right_root = getattr(
            args,
            "temporal_track_right_root",
            None,
        )
        temporal_track_right_enabled = (
            temporal_track_right_root is not None
            and float(
                getattr(args, "temporal_track_right_weight", 0.0)
            )
            > 0.0
        )
        if temporal_track_right_enabled:
            right_image_key = raw_right_path(
                args.root,
                image_key,
            ).relative_to(args.root)
            right_cache_path = (
                Path(temporal_track_right_root)
                / right_image_key.with_suffix(".npz")
            )
            if right_cache_path.exists():
                with np.load(right_cache_path) as cache_data:
                    if (
                        "track_depth_map" in cache_data
                        and "track_weight_map" in cache_data
                    ):
                        right_track_depth_map = np.asarray(
                            cache_data["track_depth_map"],
                            dtype=np.float32,
                        )
                        right_track_weight_map = np.asarray(
                            cache_data["track_weight_map"],
                            dtype=np.float32,
                        )
                        (
                            cache_height,
                            cache_width,
                        ) = right_track_depth_map.shape
                        ys, xs = np.nonzero(
                            np.isfinite(right_track_depth_map)
                            & (right_track_depth_map > 0)
                            & np.isfinite(right_track_weight_map)
                            & (right_track_weight_map > 0)
                        )
                        if len(xs):
                            weights_local = right_track_weight_map[
                                ys, xs
                            ]
                            max_track_points = int(
                                getattr(
                                    args,
                                    "max_temporal_track_points",
                                    512,
                                )
                            )
                            if len(xs) > max_track_points:
                                keep = np.argsort(
                                    weights_local
                                )[-max_track_points:]
                                xs = xs[keep]
                                ys = ys[keep]
                            temporal_track_right_points = np.stack(
                                [
                                    xs.astype(np.float32)
                                    * float(args.width)
                                    / float(cache_width),
                                    ys.astype(np.float32)
                                    * float(args.height)
                                    / float(cache_height),
                                ],
                                axis=1,
                            )
                            temporal_track_right_depth = (
                                right_track_depth_map[ys, xs].astype(
                                    np.float32
                                )
                            )
                            temporal_track_right_weight = (
                                right_track_weight_map[ys, xs].astype(
                                    np.float32
                                )
                            )
        if include_gt:
            depth_key = (
                record["depth"]
                if "depth" in record
                else record["target_depth"]
            )
            depth_raw = tifffile.imread(
                str(args.root / depth_key)
            ).astype(np.float32)
            gt_depth = undistort_then_resize_depth(
                depth_raw,
                calibration.left_k,
                calibration.left_dist,
                args.width,
                args.height,
            )
            right_depth_path = raw_right_depth_path(
                args.root,
                depth_key,
            )
            if right_depth_path.exists():
                right_depth_raw = tifffile.imread(
                    str(right_depth_path)
                ).astype(np.float32)
                gt_right_depth = undistort_then_resize_depth(
                    right_depth_raw,
                    calibration.right_k,
                    calibration.right_dist,
                    args.width,
                    args.height,
                )
            point_boundary = boundary_mask(gt_depth)
            px = np.clip(
                np.round(points_left[:, 0]).astype(int),
                0,
                args.width - 1,
            )
            py = np.clip(
                np.round(points_left[:, 1]).astype(int),
                0,
                args.height - 1,
            )
            boundary_flags = point_boundary[py, px]
        frames.append(
            RawStereoFrame(
                image_key=image_key,
                left=left_image.astype(np.float32),
                right=right_image.astype(np.float32),
                points_left=points_left.astype(np.float32),
                points_right=points_right.astype(np.float32),
                depth_left=depth_left.astype(np.float32),
                depth_right=depth_right.astype(np.float32),
                weights=weights,
                anchor_weights=anchor_weights,
                boundary_flags=boundary_flags,
                gt_depth=gt_depth,
                gt_right_depth=gt_right_depth,
                raw_matches=raw_matches,
                boundary_anchors=int(
                    boundary_anchor_flags[selected].sum()
                ),
                temporal_track_points=(
                    temporal_track_points
                    if len(temporal_track_points)
                    else None
                ),
                temporal_track_depth=(
                    temporal_track_depth
                    if len(temporal_track_depth)
                    else None
                ),
                temporal_track_weight=(
                    temporal_track_weight
                    if len(temporal_track_weight)
                    else None
                ),
                temporal_track_right_points=(
                    temporal_track_right_points
                    if len(temporal_track_right_points)
                    else None
                ),
                temporal_track_right_depth=(
                    temporal_track_right_depth
                    if len(temporal_track_right_depth)
                    else None
                ),
                temporal_track_right_weight=(
                    temporal_track_right_weight
                    if len(temporal_track_right_weight)
                    else None
                ),
            )
        )
    return frames


def render_pseudo_source(
    reference_image: torch.Tensor,
    reference_depth: torch.Tensor,
    reference_k: torch.Tensor,
    source_k: torch.Tensor,
    reference_to_source: torch.Tensor,
    fill_iterations: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-splat a reference view into a pseudo source image.

    The pseudo source is rendered from the detached reference prediction with
    a nearest-depth z-buffer. Holes are filled from neighbouring splatted
    pixels, then from the reference image. The returned visibility mask marks
    reference pixels that won the z-buffer and therefore supplied the pseudo
    view.
    """
    batch, channels, height, width = reference_image.shape
    device = reference_image.device
    dtype = reference_image.dtype
    reference = reference_image.detach().cpu().float().numpy()
    depth = reference_depth.detach().cpu().float().numpy()
    ref_k = reference_k.detach().cpu().float().numpy()
    src_k = source_k.detach().cpu().float().numpy()
    transform = (
        reference_to_source.detach().cpu().float().numpy()
    )
    ys, xs = np.mgrid[0:height, 0:width].astype(
        np.float32
    )
    rendered = np.zeros_like(reference)
    filled = np.zeros(
        (batch, height, width),
        dtype=bool,
    )
    visible = np.zeros(
        (batch, height, width),
        dtype=np.float32,
    )
    for index in range(batch):
        z_depth = np.maximum(depth[index, 0], 1e-6)
        fx = ref_k[index, 0, 0]
        fy = ref_k[index, 1, 1]
        cx = ref_k[index, 0, 2]
        cy = ref_k[index, 1, 2]
        ray_x = (xs - cx) / max(float(fx), 1e-6)
        ray_y = (ys - cy) / max(float(fy), 1e-6)
        cam_x = ray_x * z_depth
        cam_y = ray_y * z_depth
        points = np.stack(
            [
                cam_x,
                cam_y,
                z_depth,
                np.ones_like(z_depth),
            ],
            axis=0,
        ).reshape(4, -1)
        source_points = transform[index] @ points
        source_z = source_points[2]
        valid = source_z > 1e-4
        safe_z = np.where(
            valid,
            source_z,
            1.0,
        )
        u = (
            src_k[index, 0, 0]
            * source_points[0]
            / safe_z
            + src_k[index, 0, 2]
        )
        v = (
            src_k[index, 1, 1]
            * source_points[1]
            / safe_z
            + src_k[index, 1, 2]
        )
        valid &= (
            np.isfinite(u)
            & np.isfinite(v)
            & (u >= 0)
            & (u <= width - 1)
            & (v >= 0)
            & (v <= height - 1)
        )
        source_pixels = np.flatnonzero(valid)
        if source_pixels.size == 0:
            continue
        dest_x = np.rint(
            u[source_pixels]
        ).astype(np.int64).clip(0, width - 1)
        dest_y = np.rint(
            v[source_pixels]
        ).astype(np.int64).clip(0, height - 1)
        destination = dest_y * width + dest_x
        order = np.argsort(
            source_z[source_pixels],
            kind="mergesort",
        )
        sorted_destination = destination[order]
        unique_destination, first = np.unique(
            sorted_destination,
            return_index=True,
        )
        chosen_local = order[first]
        chosen_source = source_pixels[chosen_local]
        rendered[index].reshape(
            channels,
            height * width,
        )[
            :,
            unique_destination,
        ] = reference[index].reshape(
            channels,
            height * width,
        )[:, chosen_source]
        filled[index].reshape(-1)[
            unique_destination
        ] = True
        visible[index].reshape(-1)[
            chosen_source
        ] = 1.0
    rendered_tensor = torch.from_numpy(rendered).to(
        device=device,
        dtype=dtype,
    )
    occupancy = torch.from_numpy(
        filled.astype(np.float32)
    ).unsqueeze(1).to(device=device, dtype=dtype)
    if fill_iterations > 0:
        neighbor_kernel = torch.ones(
            (
                channels,
                1,
                3,
                3,
            ),
            device=device,
            dtype=dtype,
        )
        count_kernel = torch.ones(
            (1, 1, 3, 3),
            device=device,
            dtype=dtype,
        )
        for _ in range(fill_iterations):
            numerator = F.conv2d(
                rendered_tensor * occupancy,
                neighbor_kernel,
                padding=1,
                groups=channels,
            )
            denominator = F.conv2d(
                occupancy,
                count_kernel,
                padding=1,
            )
            update = (
                (occupancy < 0.5)
                & (denominator > 0.5)
            )
            rendered_tensor = torch.where(
                update,
                numerator
                / denominator.clamp_min(1.0),
                rendered_tensor,
            )
            occupancy = torch.where(
                update,
                torch.ones_like(occupancy),
                occupancy,
            )
    rendered_tensor = torch.where(
        occupancy > 0.5,
        rendered_tensor,
        reference_image.detach(),
    )
    visibility = torch.from_numpy(visible).unsqueeze(1).to(
        device=device,
        dtype=dtype,
    )
    return rendered_tensor.detach(), visibility.detach()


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
            "visible_boundary": empty,
            "visible_nonboundary": empty,
            "occluded_boundary": empty,
            "projectable_boundary": empty,
            "legacy_boundary": empty,
        }
    fill_value = float(np.median(gt[interior]))
    filled = np.where(valid, gt, fill_value).astype(np.float32)
    log_depth = np.log(
        np.maximum(filled, 1e-6)
    ).astype(np.float32)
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
    visible = visibility["visible"] & valid
    return {
        "visible_boundary": boundary & visible,
        "visible_nonboundary": visible & ~boundary,
        "occluded_boundary": boundary
        & visibility["occluded"]
        & valid,
        "projectable_boundary": boundary
        & ~visibility["out_of_view"]
        & valid,
        "legacy_boundary": boundary_mask(gt) & interior,
    }


def interior_mask(valid: np.ndarray) -> np.ndarray:
    interior = valid.copy()
    interior[:, :-1] &= valid[:, 1:]
    interior[:, 1:] &= valid[:, :-1]
    interior[:-1, :] &= valid[1:, :]
    interior[1:, :] &= valid[:-1, :]
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    return interior


def gradient_magnitude(value: np.ndarray) -> np.ndarray:
    gx, gy = np.gradient(value, axis=(1, 0))
    return np.sqrt(gx**2 + gy**2 + 1e-8)


def balanced_evenly_spaced_rows(
    rows: list[dict],
    maximum: int,
    group_key: str = "scene",
) -> list[dict]:
    if maximum <= 0 or not rows:
        return []
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get(group_key, "")), []).append(row)
    scenes = sorted(groups)
    quotas = {scene: 0 for scene in scenes}
    remaining = min(int(maximum), len(rows))
    while remaining > 0:
        progressed = False
        for scene in scenes:
            if remaining <= 0:
                break
            if quotas[scene] < len(groups[scene]):
                quotas[scene] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    selected: list[dict] = []
    for scene in scenes:
        selected.extend(
            evenly_spaced_rows(groups[scene], quotas[scene])
        )
    return selected


def scene_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        scene = str(record.get("scene", ""))
        counts[scene] = counts.get(scene, 0) + 1
    return dict(sorted(counts.items()))


def frame_scene_counts(
    frames: list[RawStereoFrame],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for frame in frames:
        scene = str(frame.image_key).split("/", 1)[0]
        counts[scene] = counts.get(scene, 0) + 1
    return dict(sorted(counts.items()))


def evaluate_clean_matcher(
    model: SeparateStereoCostVolumeNet,
    loader: DataLoader,
    args: argparse.Namespace,
    left_k: torch.Tensor,
    right_k: torch.Tensor,
    transform: torch.Tensor,
    left_k_vis: np.ndarray,
    right_k_vis: np.ndarray,
    transform_meters: np.ndarray,
    device: torch.device,
) -> dict:
    model.eval()
    endpoint_errors = []
    boundary_endpoint_errors = []
    dense_rows = []
    with torch.no_grad():
        for batch in loader:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            points_left = batch["points_left"].to(device)
            points_right = batch["points_right"].to(device)
            depth_gt_points = batch["depth"].to(device)
            weight = batch["weight"].to(device)
            mask = weight > 0
            boundary_flag = batch["boundary"].to(device) & mask
            batch_size = left.shape[0]
            output = model(
                left,
                right,
                left_k.expand(batch_size, -1, -1),
                right_k.expand(batch_size, -1, -1),
                transform.expand(batch_size, -1, -1),
            )
            depth_points = sample_map(
                output["depth"],
                points_left,
                args.width,
                args.height,
            ).squeeze(-1)
            projected = project_to_right(
                points_left,
                depth_points,
                left_k,
                right_k,
                transform,
            )
            error = torch.linalg.norm(
                projected - points_right,
                dim=-1,
            )
            endpoint_errors.extend(
                error[mask].cpu().numpy().tolist()
            )
            if boundary_flag.any():
                boundary_endpoint_errors.extend(
                    error[boundary_flag].cpu().numpy().tolist()
                )
            depth_full = F.interpolate(
                output["depth"],
                size=(args.height, args.width),
                mode="bilinear",
                align_corners=False,
            )
            entropy_full = F.interpolate(
                output["entropy"],
                size=(args.height, args.width),
                mode="bilinear",
                align_corners=False,
            )
            for index in range(batch_size):
                if "gt_right_depth" not in batch:
                    continue
                gt = batch["gt_depth"][index, 0].numpy()
                gt_right = batch[
                    "gt_right_depth"
                ][index, 0].numpy()
                prediction = depth_full[
                    index, 0
                ].cpu().numpy()
                entropy = entropy_full[
                    index, 0
                ].cpu().numpy()
                valid = (
                    np.isfinite(gt)
                    & np.isfinite(prediction)
                    & (gt > 0)
                    & (prediction > 0)
                    & np.isfinite(gt_right)
                    & (gt_right > 0)
                )
                if int(valid.sum()) < 100:
                    continue
                scale = float(
                    np.median(
                        gt[valid] / prediction[valid]
                    )
                )
                scaled = prediction * scale
                prediction_to_gt_scale = float(
                    np.median(
                        prediction[valid] / gt[valid]
                    )
                )
                gt_std = float(np.std(gt[valid]))
                gt_p25, gt_p75 = np.percentile(
                    gt[valid],
                    [25.0, 75.0],
                )
                gt_iqr = float(gt_p75 - gt_p25)
                gt_p10, gt_p90 = np.percentile(
                    gt[valid],
                    [10.0, 90.0],
                )
                gt_p90_p10 = float(gt_p90 - gt_p10)
                pred_std = float(np.std(scaled[valid]))
                pred_p25, pred_p75 = np.percentile(
                    scaled[valid],
                    [25.0, 75.0],
                )
                pred_iqr = float(pred_p75 - pred_p25)
                pred_p10, pred_p90 = np.percentile(
                    scaled[valid],
                    [10.0, 90.0],
                )
                pred_p90_p10 = float(pred_p90 - pred_p10)
                visibility = visibility_masks(
                    gt,
                    gt_right,
                    left_k_vis,
                    right_k_vis,
                    transform_meters,
                )
                masks = clean_boundary_masks(gt, visibility)
                log_pred = np.log(
                    np.maximum(scaled, 1e-6)
                ).astype(np.float32)
                gx = cv2.Sobel(
                    log_pred,
                    cv2.CV_32F,
                    1,
                    0,
                    ksize=3,
                )
                gy = cv2.Sobel(
                    log_pred,
                    cv2.CV_32F,
                    0,
                    1,
                    ksize=3,
                )
                gradient = np.sqrt(gx * gx + gy * gy)
                union = (
                    masks["visible_boundary"]
                    | masks["visible_nonboundary"]
                )
                labels = masks["visible_boundary"][union]
                scores = gradient[union]
                local_auc = (
                    auroc(labels, scores)
                    if union.sum() >= 40
                    and labels.sum() >= 20
                    and (~labels).sum() >= 20
                    else None
                )
                interior = interior_mask(valid)
                gt_map = np.where(valid, gt, 0.0)
                pred_map = np.where(valid, scaled, 0.0)
                gt_grad = gradient_magnitude(gt_map)
                pred_grad = gradient_magnitude(pred_map)
                image_np = batch["left"][index].cpu().numpy()
                gray = np.mean(image_np, axis=0)
                texture_grad = gradient_magnitude(
                    np.where(valid, gray, 0.0)
                )
                if int(interior.sum()) >= 100:
                    gt_grad_masked = gt_grad[interior]
                    pred_grad_masked = pred_grad[interior]
                    texture_grad_masked = texture_grad[interior]
                    gt_edge_threshold = float(
                        np.quantile(gt_grad_masked, 0.90)
                    )
                    gt_low_threshold = float(
                        np.quantile(gt_grad_masked, 0.25)
                    )
                    texture_threshold = float(
                        np.quantile(texture_grad_masked, 0.75)
                    )
                    edge_mask = interior & (
                        gt_grad >= gt_edge_threshold
                    )
                    texture_only = (
                        interior
                        & (texture_grad >= texture_threshold)
                        & (gt_grad <= gt_low_threshold)
                    )
                    edge_recall = (
                        float(
                            np.mean(pred_grad[edge_mask])
                            / max(
                                np.mean(gt_grad[edge_mask]),
                                1e-8,
                            )
                        )
                        if edge_mask.any()
                        else None
                    )
                    texture_leak = (
                        float(
                            np.mean(pred_grad[texture_only])
                            / max(
                                np.mean(pred_grad_masked),
                                1e-8,
                            )
                        )
                        if texture_only.any()
                        else None
                    )
                else:
                    edge_recall = None
                    texture_leak = None
                legacy = masks["legacy_boundary"]
                dense_rows.append(
                    {
                        "scaled_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            valid,
                        ),
                        "unscaled_abs_rel": absolute_relative_error(
                            prediction,
                            gt,
                            valid,
                        ),
                        "visible_smooth_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            masks["visible_nonboundary"]
                            & valid,
                        ),
                        "unscaled_visible_smooth_abs_rel": (
                            absolute_relative_error(
                                prediction,
                                gt,
                                masks["visible_nonboundary"]
                                & valid,
                            )
                        ),
                        "visible_boundary_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            masks["visible_boundary"]
                            & valid,
                        ),
                        "unscaled_visible_boundary_abs_rel": (
                            absolute_relative_error(
                                prediction,
                                gt,
                                masks["visible_boundary"]
                                & valid,
                            )
                        ),
                        "occluded_boundary_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            masks["occluded_boundary"]
                            & valid,
                        ),
                        "unscaled_occluded_boundary_abs_rel": (
                            absolute_relative_error(
                                prediction,
                                gt,
                                masks["occluded_boundary"]
                                & valid,
                            )
                        ),
                        "projectable_boundary_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            masks["projectable_boundary"]
                            & valid,
                        ),
                        "unscaled_projectable_boundary_abs_rel": (
                            absolute_relative_error(
                                prediction,
                                gt,
                                masks["projectable_boundary"]
                                & valid,
                            )
                        ),
                        "legacy_boundary_abs_rel": absolute_relative_error(
                            scaled,
                            gt,
                            legacy & valid,
                        ),
                        "prediction_to_gt_scale": (
                            prediction_to_gt_scale
                        ),
                        "scaled_std_ratio": (
                            pred_std / max(gt_std, 1e-8)
                        ),
                        "scaled_iqr_ratio": (
                            pred_iqr / max(gt_iqr, 1e-8)
                        ),
                        "scaled_p90_p10_ratio": (
                            pred_p90_p10 / max(gt_p90_p10, 1e-8)
                        ),
                        "edge_recall": edge_recall,
                        "texture_leak": texture_leak,
                        "visible_boundary_gradient_auroc": local_auc,
                        "visible_boundary_entropy": (
                            float(
                                np.mean(
                                    entropy[
                                        masks[
                                            "visible_boundary"
                                        ]
                                        & valid
                                    ]
                                )
                            )
                            if int(
                                (
                                    masks["visible_boundary"]
                                    & valid
                                ).sum()
                            )
                            else None
                        ),
                        "out_of_view_boundary_fraction": (
                            float(
                                np.mean(
                                    visibility["out_of_view"][
                                        legacy
                                    ]
                                )
                            )
                            if legacy.any()
                            else None
                        ),
                    }
                )
    model.train()
    endpoints = np.asarray(
        endpoint_errors,
        dtype=np.float64,
    )
    boundary_endpoints = np.asarray(
        boundary_endpoint_errors,
        dtype=np.float64,
    )
    result = {
        "endpoint_points": int(len(endpoints)),
        "endpoint_error_median_px": (
            float(np.median(endpoints))
            if len(endpoints)
            else None
        ),
        "endpoint_hit_at_5px": (
            float(np.mean(endpoints <= 5.0))
            if len(endpoints)
            else None
        ),
        "boundary_endpoint_points": int(
            len(boundary_endpoints)
        ),
        "boundary_endpoint_error_median_px": (
            float(np.median(boundary_endpoints))
            if len(boundary_endpoints)
            else None
        ),
        "boundary_endpoint_hit_at_5px": (
            float(np.mean(boundary_endpoints <= 5.0))
            if len(boundary_endpoints)
            else None
        ),
        "dense_frames": len(dense_rows),
    }
    for key in (
        "scaled_abs_rel",
        "unscaled_abs_rel",
        "visible_smooth_abs_rel",
        "unscaled_visible_smooth_abs_rel",
        "visible_boundary_abs_rel",
        "unscaled_visible_boundary_abs_rel",
        "occluded_boundary_abs_rel",
        "unscaled_occluded_boundary_abs_rel",
        "projectable_boundary_abs_rel",
        "unscaled_projectable_boundary_abs_rel",
        "legacy_boundary_abs_rel",
        "prediction_to_gt_scale",
        "scaled_std_ratio",
        "scaled_iqr_ratio",
        "scaled_p90_p10_ratio",
        "edge_recall",
        "texture_leak",
        "visible_boundary_gradient_auroc",
        "visible_boundary_entropy",
        "out_of_view_boundary_fraction",
    ):
        values = [
            float(row[key])
            for row in dense_rows
            if row.get(key) is not None
            and np.isfinite(float(row[key]))
        ]
        result[key] = float(np.mean(values)) if values else None
    if (
        result["visible_boundary_abs_rel"] is not None
        and result[
            "visible_boundary_gradient_auroc"
        ]
        is not None
    ):
        result["dense_score_clean"] = float(
            result["visible_boundary_abs_rel"]
            + 0.25
            * (
                1.0
                - result[
                    "visible_boundary_gradient_auroc"
                ]
            )
        )
    else:
        result["dense_score_clean"] = None
    selection_terms = [
        result["scaled_abs_rel"],
        result["visible_smooth_abs_rel"],
        result["visible_boundary_abs_rel"],
        result["occluded_boundary_abs_rel"],
    ]
    if (
        all(value is not None for value in selection_terms)
        and result["visible_boundary_gradient_auroc"]
        is not None
    ):
        # Scale-invariant structural selection score. Unscaled metrics
        # remain reported separately for dataset/calibration auditing.
        result["selection_score_clean"] = float(
            0.25 * sum(selection_terms)
            + 0.25
            * (
                1.0
                - result[
                    "visible_boundary_gradient_auroc"
                ]
            )
        )
    else:
        result["selection_score_clean"] = None
    return result


def soft_cap(
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return value / (1.0 + value / max(scale, 1e-6))


def weighted_mean(
    value: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def anchor_loss(
    output: dict[str, torch.Tensor],
    points: torch.Tensor,
    depth_gt: torch.Tensor,
    weights: torch.Tensor,
    inverse_bins: torch.Tensor,
    width: int,
    height: int,
    ce_ratio: float = 1.0,
    log_depth_ratio: float = 0.5,
) -> torch.Tensor:
    sampled_logits = sample_map(
        output["logits"],
        points,
        width,
        height,
    )
    sampled_depth = sample_map(
        output["depth"],
        points,
        width,
        height,
    ).squeeze(-1)
    inverse_target = 1.0 / depth_gt.clamp_min(1e-5)
    target_bin = torch.argmin(
        torch.abs(
            inverse_target.unsqueeze(-1)
            - inverse_bins.reshape(1, 1, -1)
        ),
        dim=-1,
    )
    ce = F.cross_entropy(
        sampled_logits.reshape(
            -1,
            len(inverse_bins),
        ),
        target_bin.reshape(-1),
        reduction="none",
    ).reshape_as(depth_gt)
    log_depth = F.smooth_l1_loss(
        torch.log(sampled_depth.clamp_min(1e-5)),
        torch.log(depth_gt.clamp_min(1e-5)),
        beta=0.05,
        reduction="none",
    )
    mask = weights > 0
    return (
        (
            ce_ratio * ce
            + log_depth_ratio * log_depth
        )
        * weights
        * mask
    ).sum() / (weights * mask).sum().clamp_min(1.0)


def temporal_track_log_depth_loss(
    depth: torch.Tensor,
    points: torch.Tensor,
    target_depth: torch.Tensor,
    weights: torch.Tensor,
    counts: torch.Tensor,
    width: int,
    height: int,
    min_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sampled = sample_map(
        depth,
        points,
        width,
        height,
    ).squeeze(-1)
    losses = []
    support = []
    for index in range(depth.shape[0]):
        mask = (
            (weights[index] > 0)
            & (target_depth[index] > 0)
            & (sampled[index] > 0)
            & torch.isfinite(sampled[index])
        )
        count = int(mask.sum())
        support.append(
            float(count)
            / max(int(counts[index]), 1)
        )
        if count < int(min_points):
            continue
        predicted_log = torch.log(
            sampled[index, mask].clamp_min(1e-5)
        )
        target_log = torch.log(
            target_depth[index, mask].clamp_min(1e-5)
        )
        predicted_log = predicted_log - predicted_log.mean()
        target_log = target_log - target_log.mean()
        error = F.smooth_l1_loss(
            predicted_log,
            target_log,
            beta=0.10,
            reduction="none",
        )
        local_weight = weights[index, mask]
        losses.append(
            (error * local_weight).sum()
            / local_weight.sum().clamp_min(1e-6)
        )
    coverage = (
        depth.new_tensor(sum(support) / max(len(support), 1))
        if support
        else depth.new_zeros(())
    )
    if not losses:
        return depth.new_zeros(()), coverage
    return torch.stack(losses).mean(), coverage


def symmetric_contrastive_loss(
    left_features: torch.Tensor,
    right_features: torch.Tensor,
    points_left: torch.Tensor,
    points_right: torch.Tensor,
    weights: torch.Tensor,
    width: int,
    height: int,
    temperature: float,
) -> torch.Tensor:
    left_high = F.normalize(left_features, dim=1)
    right_high = F.normalize(right_features, dim=1)
    sampled_left = sample_map(
        left_high,
        points_left,
        width,
        height,
    )
    sampled_right = sample_map(
        right_high,
        points_right,
        width,
        height,
    )
    sampled_left = F.normalize(sampled_left, dim=-1)
    sampled_right = F.normalize(sampled_right, dim=-1)
    similarity = (
        torch.bmm(
            sampled_left,
            sampled_right.transpose(1, 2),
        )
        / max(temperature, 1e-4)
    )
    valid = weights > 0
    count = sampled_left.shape[1]
    labels = torch.arange(
        count,
        device=weights.device,
    ).unsqueeze(0).expand(weights.shape[0], -1)
    column_mask = valid.unsqueeze(1)
    forward_logits = similarity.masked_fill(
        ~column_mask,
        -1.0e9,
    )
    reverse_logits = similarity.transpose(1, 2).masked_fill(
        ~column_mask,
        -1.0e9,
    )
    forward_ce = F.cross_entropy(
        forward_logits.reshape(-1, count),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(weights)
    reverse_ce = F.cross_entropy(
        reverse_logits.reshape(-1, count),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(weights)
    masked_weights = weights * valid.float()
    return 0.5 * (
        (forward_ce + reverse_ce) * masked_weights
    ).sum() / masked_weights.sum().clamp_min(1.0)


class LogDepthFusionModel(torch.nn.Module):
    def __init__(
        self,
        first_model: torch.nn.Module,
        second_model: torch.nn.Module,
        alpha: float,
    ) -> None:
        super().__init__()
        self.first_model = first_model
        self.second_model = second_model
        self.alpha = float(alpha)

    def forward(self, *args, **kwargs):
        first = self.first_model(*args, **kwargs)
        second = self.second_model(*args, **kwargs)
        fused = dict(first)
        first_depth = first["depth"].clamp_min(1e-6)
        second_depth = second["depth"].clamp_min(1e-6)
        fused["depth"] = torch.exp(
            (1.0 - self.alpha) * torch.log(first_depth)
            + self.alpha * torch.log(second_depth)
        )
        if "entropy" in first and "entropy" in second:
            fused["entropy"] = (
                (1.0 - self.alpha) * first["entropy"]
                + self.alpha * second["entropy"]
            )
        return fused


def blend_state_dicts(
    first: dict[str, torch.Tensor],
    second: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    if set(first) != set(second):
        raise ValueError("fusion checkpoints have different state keys")
    blended: dict[str, torch.Tensor] = {}
    for key, first_value in first.items():
        second_value = second[key]
        if first_value.shape != second_value.shape:
            raise ValueError(
                f"fusion checkpoint shape mismatch at {key}"
            )
        if torch.is_floating_point(first_value):
            blended[key] = (
                (1.0 - alpha) * first_value
                + alpha * second_value
            )
        else:
            blended[key] = first_value.clone()
    return blended


def main() -> int:
    args = parse_args()
    if args.fusion_checkpoint is not None and not args.eval_only:
        raise ValueError(
            "--fusion-checkpoint is only supported with --eval-only"
        )
    if not 0.0 <= float(args.fusion_alpha) <= 1.0:
        raise ValueError("--fusion-alpha must lie in [0, 1]")
    if not 0.0 <= float(args.pseudo_stereo_mix) <= 1.0:
        raise ValueError(
            "--pseudo-stereo-mix must lie in [0, 1]"
        )
    if not 0.0 <= float(args.dense_visibility_floor) <= 1.0:
        raise ValueError(
            "--dense-visibility-floor must lie in [0, 1]"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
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
        dtype=np.float32,
    ).copy()
    transform_np[:3, 3] /= 1000.0
    left_k_vis_np = left_k_np.astype(np.float32)
    right_k_vis_np = right_k_np.astype(np.float32)
    fold_root = (
        args.fold_root
        if args.fold_root is not None
        else (
            args.project_root
            / "manifests_protocols/folds"
            / f"fold{args.fold}"
        )
    )
    train_target_records = (
        []
        if args.eval_only
        else unique_target_records(
            read_jsonl(
                fold_root / "train_triplets.jsonl"
            )
        )
    )
    if args.balanced_train_sampling:
        train_records = balanced_evenly_spaced_rows(
            train_target_records,
            args.train_frames,
        )
    else:
        train_records = evenly_spaced_rows(
            train_target_records,
            args.train_frames,
        )
    val_records = read_jsonl(
        fold_root / args.val_manifest_name
    )
    if args.val_scene is not None:
        val_records = [
            record
            for record in val_records
            if str(record.get("scene")) == args.val_scene
        ]
    if args.balanced_val_sampling:
        val_records = balanced_evenly_spaced_rows(
            val_records,
            args.val_frames,
        )
    else:
        val_records = evenly_spaced_rows(
            val_records,
            args.val_frames,
        )
    start = time.time()
    train_frames = prepare_raw_frames(
        train_records,
        args,
        calibration,
        left_k_np,
        right_k_np,
        transform_np.astype(np.float64),
        include_gt=False,
    )
    val_frames = prepare_raw_frames(
        val_records,
        args,
        calibration,
        left_k_np,
        right_k_np,
        transform_np.astype(np.float64),
        include_gt=True,
    )
    if (
        (not args.eval_only and len(train_frames) < 1)
        or len(val_frames) < 1
    ):
        raise RuntimeError(
            f"insufficient frames train={len(train_frames)} "
            f"val={len(val_frames)}"
        )
    train_loader = (
        None
        if args.eval_only
        else DataLoader(
            RawStereoDataset(
                train_frames,
                args.max_points,
                args.max_temporal_track_points,
            ),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
            collate_fn=collate_raw_frames,
        )
    )
    val_loader = DataLoader(
        RawStereoDataset(
            val_frames,
            args.max_points,
            args.max_temporal_track_points,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_raw_frames,
    )
    init_checkpoint_data = None
    if args.init_checkpoint is not None:
        init_checkpoint_data = torch.load(
            args.init_checkpoint,
            map_location=device,
        )
    fusion_checkpoint_data = None
    if args.fusion_checkpoint is not None:
        fusion_checkpoint_data = torch.load(
            args.fusion_checkpoint,
            map_location=device,
        )
    model_input_mode = (
        str(
            init_checkpoint_data["config"].get(
                "input_mode",
                args.input_mode,
            )
        )
        if init_checkpoint_data is not None
        else args.input_mode
    )
    args.input_mode = model_input_mode
    model = SeparateStereoCostVolumeNet(
        num_depth_bins=args.num_depth_bins,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        shared_encoder=args.shared_encoder,
        input_mode=model_input_mode,
    ).to(device)
    if init_checkpoint_data is not None:
        model.load_state_dict(
            init_checkpoint_data["model"]
        )
    if fusion_checkpoint_data is not None:
        if init_checkpoint_data is None:
            raise ValueError(
                "--fusion-checkpoint requires --init-checkpoint"
            )
        fusion_input_mode = str(
            fusion_checkpoint_data["config"].get(
                "input_mode",
                model_input_mode,
            )
        )
        if fusion_input_mode != model_input_mode:
            raise ValueError(
                "fusion checkpoints have different input modes"
            )
        if args.fusion_mode == "weight":
            model.load_state_dict(
                blend_state_dicts(
                    init_checkpoint_data["model"],
                    fusion_checkpoint_data["model"],
                    float(args.fusion_alpha),
                )
            )
        else:
            second_model = SeparateStereoCostVolumeNet(
                num_depth_bins=args.num_depth_bins,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                shared_encoder=args.shared_encoder,
                input_mode=model_input_mode,
            ).to(device)
            second_model.load_state_dict(
                fusion_checkpoint_data["model"]
            )
            model = LogDepthFusionModel(
                model,
                second_model,
                float(args.fusion_alpha),
            )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    left_k = torch.from_numpy(left_k_np[None]).float().to(device)
    right_k = torch.from_numpy(right_k_np[None]).float().to(device)
    transform = torch.from_numpy(
        transform_np[None]
    ).float().to(device)
    inverse_transform = torch.linalg.inv(transform)
    if args.eval_only:
        metrics = evaluate_clean_matcher(
            model,
            val_loader,
            args,
            left_k,
            right_k,
            transform,
            left_k_vis_np,
            right_k_vis_np,
            transform_np.astype(np.float64),
            device,
        )
        output_path = args.out / "eval_clean.json"
        output_path.write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(metrics, indent=2), flush=True)
        return 0
    metrics_path = args.out / "train_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    step = 0
    best_score = float("inf")
    if init_checkpoint_data is not None:
        initial_metrics = evaluate_clean_matcher(
            model,
            val_loader,
            args,
            left_k,
            right_k,
            transform,
            left_k_vis_np,
            right_k_vis_np,
            transform_np.astype(np.float64),
            device,
        )
        initial_record = {
            "event": "init_val",
            "step": 0,
            **initial_metrics,
        }
        print(json.dumps(initial_record), flush=True)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(initial_record) + "\n")
        initial_score = initial_metrics.get(
            "selection_score_clean"
        )
        if initial_score is None:
            initial_score = initial_metrics.get(
                "dense_score_clean"
            )
        initial_endpoint = initial_metrics.get(
            "endpoint_error_median_px"
        )
        if (
            initial_score is not None
            and initial_endpoint is not None
            and initial_endpoint <= 3.0
        ):
            best_score = float(initial_score)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(args),
                    "step": 0,
                    "metrics": initial_metrics,
                },
                args.out / "best.pt",
            )
    print(
        json.dumps(
            {
                "event": "start",
                "fold": args.fold,
                "train_frames": len(train_frames),
                "val_frames": len(val_frames),
                "balanced_train_sampling": bool(
                    args.balanced_train_sampling
                ),
                "balanced_val_sampling": bool(
                    args.balanced_val_sampling
                ),
                "train_scene_counts": scene_counts(
                    train_records
                ),
                "val_scene_counts": scene_counts(
                    val_records
                ),
                "prepared_train_scene_counts": (
                    frame_scene_counts(train_frames)
                ),
                "prepared_val_scene_counts": (
                    frame_scene_counts(val_frames)
                ),
                "prepare_seconds": time.time() - start,
                "train_raw_matches": int(
                    sum(frame.raw_matches for frame in train_frames)
                ),
                "train_filtered_anchors": int(
                    sum(
                        len(frame.points_left)
                        for frame in train_frames
                    )
                ),
                "val_raw_matches": int(
                    sum(frame.raw_matches for frame in val_frames)
                ),
                "val_filtered_anchors": int(
                    sum(
                        len(frame.points_left)
                        for frame in val_frames
                    )
                ),
                "train_boundary_anchors": int(
                    sum(
                        frame.boundary_anchors
                        for frame in train_frames
                    )
                ),
                "val_boundary_anchors": int(
                    sum(
                        frame.boundary_anchors
                        for frame in val_frames
                    )
                ),
                "temporal_track_root": (
                    str(args.temporal_track_root)
                    if args.temporal_track_root is not None
                    else None
                ),
                "temporal_track_weight": float(
                    args.temporal_track_weight
                ),
                "temporal_track_right_root": (
                    str(args.temporal_track_right_root)
                    if args.temporal_track_right_root is not None
                    else None
                ),
                "temporal_track_right_weight": float(
                    args.temporal_track_right_weight
                ),
                "temporal_track_mode": str(
                    args.temporal_track_mode
                ),
                "temporal_track_warmup_steps": int(
                    args.temporal_track_warmup_steps
                ),
                "temporal_track_ramp_steps": int(
                    args.temporal_track_ramp_steps
                ),
                "temporal_track_min_points": int(
                    args.temporal_track_min_points
                ),
                "temporal_track_train_frames": int(
                    sum(
                        frame.temporal_track_points is not None
                        for frame in train_frames
                    )
                ),
                "temporal_track_train_points": int(
                    sum(
                        len(frame.temporal_track_points)
                        for frame in train_frames
                        if frame.temporal_track_points is not None
                    )
                ),
                "temporal_track_right_train_frames": int(
                    sum(
                        frame.temporal_track_right_points is not None
                        for frame in train_frames
                    )
                ),
                "temporal_track_right_train_points": int(
                    sum(
                        len(frame.temporal_track_right_points)
                        for frame in train_frames
                        if frame.temporal_track_right_points is not None
                    )
                ),
                "init_checkpoint": (
                    str(args.init_checkpoint)
                    if args.init_checkpoint is not None
                    else None
                ),
                "pseudo_stereo_mix": float(
                    args.pseudo_stereo_mix
                ),
                "pseudo_fill_iterations": int(
                    args.pseudo_fill_iterations
                ),
                "anchor_weight": float(args.anchor_weight),
                "anchor_ce_ratio": float(
                    args.anchor_ce_ratio
                ),
                "anchor_log_depth_ratio": float(
                    args.anchor_log_depth_ratio
                ),
                "dense_visibility_floor": float(
                    args.dense_visibility_floor
                ),
                "decouple_boundary_anchor_weight": bool(
                    args.decouple_boundary_anchor_weight
                ),
                "photo_weight": float(args.photo_weight),
                "census_weight": float(args.census_weight),
                "cycle_weight": float(
                    args.lr_consistency_weight
                ),
                "smooth_weight": float(args.smooth_weight),
                "contrastive_weight": float(
                    args.contrastive_weight
                ),
            }
        ),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            step += 1
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            points_left = batch["points_left"].to(device)
            points_right = batch["points_right"].to(device)
            depth_left_gt = batch["depth_left"].to(device)
            depth_right_gt = batch["depth_right"].to(device)
            weights = batch["weight"].to(device)
            anchor_weights = batch[
                "anchor_weight"
            ].to(device)
            temporal_track_points = batch[
                "temporal_track_points"
            ].to(device)
            temporal_track_depth = batch[
                "temporal_track_depth"
            ].to(device)
            temporal_track_weight = batch[
                "temporal_track_weight"
            ].to(device)
            temporal_track_count = batch[
                "temporal_track_count"
            ].to(device)
            temporal_track_right_points = batch[
                "temporal_track_right_points"
            ].to(device)
            temporal_track_right_depth = batch[
                "temporal_track_right_depth"
            ].to(device)
            temporal_track_right_weight = batch[
                "temporal_track_right_weight"
            ].to(device)
            temporal_track_right_count = batch[
                "temporal_track_right_count"
            ].to(device)
            batch_size = left.shape[0]
            left_k_batch = left_k.expand(batch_size, -1, -1)
            right_k_batch = right_k.expand(batch_size, -1, -1)
            transform_batch = transform.expand(batch_size, -1, -1)
            inverse_transform_batch = inverse_transform.expand(
                batch_size,
                -1,
                -1,
            )
            (
                output_lr,
                output_rl,
                encoded,
            ) = model.forward_bidirectional_features(
                left,
                right,
                left_k_batch,
                right_k_batch,
                transform_batch,
                inverse_transform_batch,
            )
            anchor_lr = anchor_loss(
                output_lr,
                points_left,
                depth_left_gt,
                anchor_weights,
                model.inverse_depth_bins,
                args.width,
                args.height,
                args.anchor_ce_ratio,
                args.anchor_log_depth_ratio,
            )
            anchor_rl = anchor_loss(
                output_rl,
                points_right,
                depth_right_gt,
                anchor_weights,
                model.inverse_depth_bins,
                args.width,
                args.height,
                args.anchor_ce_ratio,
                args.anchor_log_depth_ratio,
            )
            contrastive = symmetric_contrastive_loss(
                encoded["left_high"],
                encoded["right_high"],
                points_left,
                points_right,
                weights,
                args.width,
                args.height,
                args.contrastive_temperature,
            )
            zero_distortion = torch.zeros(
                (batch_size, 4),
                device=device,
                dtype=left.dtype,
            )
            warped_right, valid_rgb_lr = warp_cross_camera(
                output_lr["source_small"],
                output_lr["depth"],
                output_lr["target_k_feature"],
                output_lr["source_k_feature"],
                transform_batch,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            warped_left, valid_rgb_rl = warp_cross_camera(
                output_rl["source_small"],
                output_rl["depth"],
                output_rl["target_k_feature"],
                output_rl["source_k_feature"],
                inverse_transform_batch,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            right_in_left, valid_cycle_lr = warp_cross_camera(
                output_rl["depth"],
                output_lr["depth"],
                output_lr["target_k_feature"],
                output_lr["source_k_feature"],
                transform_batch,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            left_in_right, valid_cycle_rl = warp_cross_camera(
                output_lr["depth"],
                output_rl["depth"],
                output_rl["target_k_feature"],
                output_rl["source_k_feature"],
                inverse_transform_batch,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            cycle_error_lr = torch.abs(
                torch.log(output_lr["depth"].clamp_min(1e-5))
                - torch.log(right_in_left.clamp_min(1e-5))
            )
            cycle_error_rl = torch.abs(
                torch.log(output_rl["depth"].clamp_min(1e-5))
                - torch.log(left_in_right.clamp_min(1e-5))
            )
            visibility_floor = float(
                args.dense_visibility_floor
            )
            visibility_lr = (
                visibility_floor
                + (1.0 - visibility_floor)
                * torch.exp(
                    -cycle_error_lr
                    / max(args.occlusion_temperature, 1e-4)
                )
            )
            visibility_rl = (
                visibility_floor
                + (1.0 - visibility_floor)
                * torch.exp(
                    -cycle_error_rl
                    / max(args.occlusion_temperature, 1e-4)
                )
            )
            dense_weight_lr = (
                valid_rgb_lr
                * valid_cycle_lr
                * visibility_lr
            ).detach()
            dense_weight_rl = (
                valid_rgb_rl
                * valid_cycle_rl
                * visibility_rl
            ).detach()
            photo_lr = soft_cap(
                photometric_error(
                    output_lr["target_small"],
                    warped_right,
                ),
                0.20,
            )
            photo_rl = soft_cap(
                photometric_error(
                    output_rl["target_small"],
                    warped_left,
                ),
                0.20,
            )
            census_lr = soft_cap(
                census_error(
                    output_lr["target_small"],
                    warped_right,
                ),
                0.25,
            )
            census_rl = soft_cap(
                census_error(
                    output_rl["target_small"],
                    warped_left,
                ),
                0.25,
            )
            real_dense_photo = 0.5 * (
                weighted_mean(photo_lr, dense_weight_lr)
                + weighted_mean(photo_rl, dense_weight_rl)
            )
            real_dense_census = 0.5 * (
                weighted_mean(census_lr, dense_weight_lr)
                + weighted_mean(census_rl, dense_weight_rl)
            )
            dense_photo = real_dense_photo
            dense_census = real_dense_census
            pseudo_dense_photo = None
            pseudo_dense_census = None
            pseudo_visible_fraction = None
            pseudo_direction = "off"
            pseudo_mix = float(args.pseudo_stereo_mix)
            if pseudo_mix > 0.0:
                reference_is_right = (step % 2 == 0)
                if reference_is_right:
                    depth_full = F.interpolate(
                        output_rl["depth"].detach(),
                        size=(args.height, args.width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    pseudo_left, pseudo_visible = (
                        render_pseudo_source(
                            right,
                            depth_full,
                            right_k_batch,
                            left_k_batch,
                            inverse_transform_batch,
                            args.pseudo_fill_iterations,
                        )
                    )
                    target_stem, target_high = (
                        model.right_encoder(
                            model._augment_input(right)
                        )
                    )
                    source_stem, source_high = (
                        model.left_encoder(
                            model._augment_input(pseudo_left)
                        )
                    )
                    pseudo_output = model._match_direction(
                        right,
                        pseudo_left,
                        target_stem,
                        target_high,
                        source_stem,
                        source_high,
                        right_k_batch,
                        left_k_batch,
                        inverse_transform_batch,
                    )
                    pseudo_transform = inverse_transform_batch
                    pseudo_direction = "right"
                else:
                    depth_full = F.interpolate(
                        output_lr["depth"].detach(),
                        size=(args.height, args.width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    pseudo_right, pseudo_visible = (
                        render_pseudo_source(
                            left,
                            depth_full,
                            left_k_batch,
                            right_k_batch,
                            transform_batch,
                            args.pseudo_fill_iterations,
                        )
                    )
                    pseudo_output = model(
                        left,
                        pseudo_right,
                        left_k_batch,
                        right_k_batch,
                        transform_batch,
                    )
                    pseudo_transform = transform_batch
                    pseudo_direction = "left"
                warped_pseudo, valid_pseudo = (
                    warp_cross_camera(
                        pseudo_output["source_small"],
                        pseudo_output["depth"],
                        pseudo_output[
                            "target_k_feature"
                        ],
                        pseudo_output[
                            "source_k_feature"
                        ],
                        pseudo_transform,
                        "radtan",
                        zero_distortion,
                        zero_distortion,
                    )
                )
                visible_small = F.avg_pool2d(
                    pseudo_visible,
                    4,
                    4,
                )
                pseudo_weight = (
                    valid_pseudo * visible_small
                ).detach()
                pseudo_photo_map = soft_cap(
                    photometric_error(
                        pseudo_output["target_small"],
                        warped_pseudo,
                    ),
                    0.20,
                )
                pseudo_census_map = soft_cap(
                    census_error(
                        pseudo_output["target_small"],
                        warped_pseudo,
                    ),
                    0.25,
                )
                pseudo_dense_photo = weighted_mean(
                    pseudo_photo_map,
                    pseudo_weight,
                )
                pseudo_dense_census = weighted_mean(
                    pseudo_census_map,
                    pseudo_weight,
                )
                dense_photo = (
                    (1.0 - pseudo_mix)
                    * real_dense_photo
                    + pseudo_mix
                    * pseudo_dense_photo
                )
                dense_census = (
                    (1.0 - pseudo_mix)
                    * real_dense_census
                    + pseudo_mix
                    * pseudo_dense_census
                )
                pseudo_visible_fraction = float(
                    pseudo_weight.mean().detach()
                )
            cycle_loss_lr = F.smooth_l1_loss(
                torch.log(output_lr["depth"].clamp_min(1e-5)),
                torch.log(right_in_left.detach().clamp_min(1e-5)),
                beta=0.10,
                reduction="none",
            )
            cycle_loss_rl = F.smooth_l1_loss(
                torch.log(output_rl["depth"].clamp_min(1e-5)),
                torch.log(left_in_right.detach().clamp_min(1e-5)),
                beta=0.10,
                reduction="none",
            )
            cycle_loss = 0.5 * (
                weighted_mean(
                    cycle_loss_lr,
                    dense_weight_lr,
                )
                + weighted_mean(
                    cycle_loss_rl,
                    dense_weight_rl,
                )
            )
            smooth = 0.5 * (
                smoothness_loss(
                    output_lr["depth"],
                    output_lr["target_small"],
                )
                + smoothness_loss(
                    output_rl["depth"],
                    output_rl["target_small"],
                )
            )
            temporal_track_scale = (
                float(args.temporal_track_weight)
                * min(
                    max(
                        (
                            step
                            - int(
                                args.temporal_track_warmup_steps
                            )
                        )
                        / max(
                            int(args.temporal_track_ramp_steps),
                            1,
                        ),
                        0.0,
                    ),
                    1.0,
                )
                if args.temporal_track_weight > 0
                else 0.0
            )
            if temporal_track_scale > 0:
                (
                    temporal_track,
                    temporal_track_coverage,
                ) = temporal_track_log_depth_loss(
                    output_lr["depth"],
                    temporal_track_points,
                    temporal_track_depth,
                    temporal_track_weight,
                    temporal_track_count,
                    args.width,
                    args.height,
                    args.temporal_track_min_points,
                )
            else:
                temporal_track = output_lr["depth"].new_zeros(())
                temporal_track_coverage = (
                    output_lr["depth"].new_zeros(())
                )
            temporal_track_right_scale = (
                float(args.temporal_track_right_weight)
                * min(
                    max(
                        (
                            step
                            - int(
                                args.temporal_track_warmup_steps
                            )
                        )
                        / max(
                            int(args.temporal_track_ramp_steps),
                            1,
                        ),
                        0.0,
                    ),
                    1.0,
                )
                if args.temporal_track_right_weight > 0
                else 0.0
            )
            if temporal_track_right_scale > 0:
                (
                    temporal_track_right,
                    temporal_track_right_coverage,
                ) = temporal_track_log_depth_loss(
                    output_rl["depth"],
                    temporal_track_right_points,
                    temporal_track_right_depth,
                    temporal_track_right_weight,
                    temporal_track_right_count,
                    args.width,
                    args.height,
                    args.temporal_track_min_points,
                )
            else:
                temporal_track_right = output_rl["depth"].new_zeros(())
                temporal_track_right_coverage = (
                    output_rl["depth"].new_zeros(())
                )
            loss = (
                args.anchor_weight * anchor_lr
                + args.anchor_weight * anchor_rl
                + args.photo_weight * dense_photo
                + args.census_weight * dense_census
                + args.lr_consistency_weight * cycle_loss
                + args.smooth_weight * smooth
                + args.contrastive_weight * contrastive
                + temporal_track_scale * temporal_track
                + temporal_track_right_scale
                * temporal_track_right
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            optimizer.step()
            if step % 25 == 0 or step <= 2:
                record = {
                    "event": "step",
                    "epoch": epoch,
                    "step": step,
                    "loss": float(loss.detach()),
                    "anchor_lr": float(anchor_lr.detach()),
                    "anchor_rl": float(anchor_rl.detach()),
                    "dense_photo": float(dense_photo.detach()),
                    "dense_census": float(
                        dense_census.detach()
                    ),
                    "cycle": float(cycle_loss.detach()),
                    "smooth": float(smooth.detach()),
                    "contrastive": float(contrastive.detach()),
                    "temporal_track": float(
                        temporal_track.detach()
                    ),
                    "temporal_track_scale": float(
                        temporal_track_scale
                    ),
                    "temporal_track_coverage": float(
                        temporal_track_coverage.detach()
                    ),
                    "temporal_track_right": float(
                        temporal_track_right.detach()
                    ),
                    "temporal_track_right_scale": float(
                        temporal_track_right_scale
                    ),
                    "temporal_track_right_coverage": float(
                        temporal_track_right_coverage.detach()
                    ),
                    "visibility_lr": float(
                        visibility_lr.mean().detach()
                    ),
                    "visibility_rl": float(
                        visibility_rl.mean().detach()
                    ),
                    "pseudo_mix": pseudo_mix,
                    "pseudo_direction": pseudo_direction,
                    "pseudo_visible_fraction": (
                        pseudo_visible_fraction
                    ),
                    "pseudo_dense_photo": (
                        float(
                            pseudo_dense_photo.detach()
                        )
                        if pseudo_dense_photo is not None
                        else None
                    ),
                    "pseudo_dense_census": (
                        float(
                            pseudo_dense_census.detach()
                        )
                        if pseudo_dense_census is not None
                        else None
                    ),
                    "elapsed_s": time.time() - start,
                }
                print(json.dumps(record), flush=True)
                with metrics_path.open(
                    "a",
                    encoding="utf-8",
                ) as handle:
                    handle.write(json.dumps(record) + "\n")
            if (
                step % args.eval_every == 0
                or step >= args.max_steps
            ):
                metrics = evaluate_clean_matcher(
                    model,
                    val_loader,
                    args,
                    left_k,
                    right_k,
                    transform,
                    left_k_vis_np,
                    right_k_vis_np,
                    transform_np.astype(np.float64),
                    device,
                )
                record = {
                    "event": "val",
                    "step": step,
                    **metrics,
                }
                print(json.dumps(record), flush=True)
                with metrics_path.open(
                    "a",
                    encoding="utf-8",
                ) as handle:
                    handle.write(json.dumps(record) + "\n")
                score = metrics.get(
                    "selection_score_clean"
                )
                if score is None:
                    score = metrics.get(
                        "dense_score_clean"
                    )
                endpoint_median = metrics[
                    "endpoint_error_median_px"
                ]
                if (
                    score is not None
                    and endpoint_median is not None
                    and endpoint_median <= 3.0
                    and score < best_score
                ):
                    best_score = score
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": vars(args),
                            "step": step,
                            "metrics": metrics,
                        },
                        args.out / "best.pt",
                    )
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": vars(args),
                        "step": step,
                        "metrics": metrics,
                    },
                    args.out / "latest.pt",
                )
            if step >= args.max_steps:
                break
        if step >= args.max_steps:
            break
    print(
        json.dumps(
            {
                "event": "done",
                "steps": step,
                "best_score": best_score,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
