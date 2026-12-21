from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile


def raw_right_path(root: Path, left_relative: str) -> Path:
    relative = left_relative.replace("/imgs/LFT/", "/imgs/RGT/")
    path = Path(relative)
    name = path.name
    if name.startswith("LFT_"):
        name = "RGT_" + name[len("LFT_") :]
    return root / path.with_name(name)


def read_raw_rgb(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    array = tifffile.imread(str(path))
    original_dtype = str(array.dtype)
    original_shape = tuple(int(value) for value in array.shape)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(
            f"unsupported RGB image shape {array.shape} at {path}"
        )
    if array.shape[2] == 4:
        array = array[..., :3]
    if array.dtype == np.uint8:
        image = array.astype(np.float32) / 255.0
    elif array.dtype == np.uint16:
        image = array.astype(np.float32) / 65535.0
    elif np.issubdtype(array.dtype, np.floating):
        image = array.astype(np.float32)
        finite = image[np.isfinite(image)]
        if finite.size and float(np.nanmax(finite)) > 1.5:
            scale = 65535.0 if float(np.nanmax(finite)) > 255.0 else 255.0
            image = image / scale
    else:
        raise TypeError(
            f"unsupported image dtype {array.dtype} at {path}"
        )
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    metadata = {
        "original_dtype": original_dtype,
        "original_shape": original_shape,
    }
    return image, metadata


def image_statistics(image: np.ndarray) -> dict[str, Any]:
    flat = image.reshape(-1, image.shape[2])
    gray = image.mean(axis=2)
    return {
        "shape": [int(value) for value in image.shape],
        "mean_rgb": [float(value) for value in flat.mean(axis=0)],
        "std_rgb": [float(value) for value in flat.std(axis=0)],
        "p01_gray": float(np.quantile(gray, 0.01)),
        "p99_gray": float(np.quantile(gray, 0.99)),
        "saturated_fraction": float(
            ((image <= 0.001) | (image >= 0.999)).mean()
        ),
        "sharpness_laplacian": float(
            cv2.Laplacian(gray, cv2.CV_32F).var()
        ),
    }


def normalize_independently(
    image: np.ndarray,
    low_quantile: float = 0.01,
    high_quantile: float = 0.99,
) -> np.ndarray:
    output = np.empty_like(image, dtype=np.float32)
    for channel in range(image.shape[2]):
        values = image[..., channel]
        low = float(np.quantile(values, low_quantile))
        high = float(np.quantile(values, high_quantile))
        if high - low <= 1e-6:
            output[..., channel] = np.clip(values, 0.0, 1.0)
        else:
            output[..., channel] = np.clip(
                (values - low) / (high - low),
                0.0,
                1.0,
            )
    return output


def resize_then_undistort(
    image: np.ndarray,
    camera_k: np.ndarray,
    distortion: np.ndarray,
    source_width: int,
    source_height: int,
    width: int,
    height: int,
) -> np.ndarray:
    resized = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    scaled_k = np.asarray(camera_k, dtype=np.float64).copy()
    scaled_k[0, :] *= float(width) / float(source_width)
    scaled_k[1, :] *= float(height) / float(source_height)
    map_x, map_y = cv2.initUndistortRectifyMap(
        scaled_k,
        np.asarray(distortion, dtype=np.float64),
        None,
        scaled_k,
        (width, height),
        cv2.CV_32FC1,
    )
    return cv2.remap(
        resized,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def undistort_then_resize(
    image: np.ndarray,
    camera_k: np.ndarray,
    distortion: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    source_height, source_width = image.shape[:2]
    map_x, map_y = cv2.initUndistortRectifyMap(
        np.asarray(camera_k, dtype=np.float64),
        np.asarray(distortion, dtype=np.float64),
        None,
        np.asarray(camera_k, dtype=np.float64),
        (source_width, source_height),
        cv2.CV_32FC1,
    )
    undistorted = cv2.remap(
        image,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.resize(
        undistorted,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def prepare_depth_like_image(
    depth: np.ndarray,
    camera_k: np.ndarray,
    distortion: np.ndarray,
    source_width: int,
    source_height: int,
    width: int,
    height: int,
) -> np.ndarray:
    resized = cv2.resize(
        depth,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    scaled_k = np.asarray(camera_k, dtype=np.float64).copy()
    scaled_k[0, :] *= float(width) / float(source_width)
    scaled_k[1, :] *= float(height) / float(source_height)
    map_x, map_y = cv2.initUndistortRectifyMap(
        scaled_k,
        np.asarray(distortion, dtype=np.float64),
        None,
        scaled_k,
        (width, height),
        cv2.CV_32FC1,
    )
    return cv2.remap(
        resized,
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def undistort_then_resize_depth(
    depth: np.ndarray,
    camera_k: np.ndarray,
    distortion: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    source_height, source_width = depth.shape[:2]
    map_x, map_y = cv2.initUndistortRectifyMap(
        np.asarray(camera_k, dtype=np.float64),
        np.asarray(distortion, dtype=np.float64),
        None,
        np.asarray(camera_k, dtype=np.float64),
        (source_width, source_height),
        cv2.CV_32FC1,
    )
    undistorted = cv2.remap(
        depth.astype(np.float32),
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.resize(
        undistorted,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


def to_gray_uint8(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )
