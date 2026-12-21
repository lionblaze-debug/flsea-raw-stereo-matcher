from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def _undistort_radtan(
    mx: torch.Tensor,
    my: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x = mx.clone()
    y = my.clone()
    for _ in range(6):
        r2 = x.square() + y.square()
        radial = 1.0 + k1 * r2 + k2 * r2.square()
        xy = x * y
        dx = 2.0 * p1 * xy + p2 * (r2 + 2.0 * x.square())
        dy = p1 * (r2 + 2.0 * y.square()) + 2.0 * p2 * xy
        x = (mx - dx) / radial.clamp_min(1e-6)
        y = (my - dy) / radial.clamp_min(1e-6)
    return x, y


def _undistort_equidistant(
    mx: torch.Tensor,
    my: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    k3: torch.Tensor,
    k4: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    theta_d = torch.sqrt(mx.square() + my.square() + 1e-12)
    theta = theta_d.clone()
    for _ in range(6):
        t2 = theta.square()
        f = theta * (1.0 + k1 * t2 + k2 * t2.square()
                     + k3 * t2.pow(3) + k4 * t2.pow(4)) - theta_d
        df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2.square() \
            + 7.0 * k3 * t2.pow(3) + 9.0 * k4 * t2.pow(4)
        theta = theta - f / df.clamp_min(1e-6)
    radius = torch.tan(theta)
    safe = theta_d.clamp_min(1e-6)
    return radius * mx / safe, radius * my / safe


def _project_radtan(
    x: torch.Tensor,
    y: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r2 = x.square() + y.square()
    radial = 1.0 + k1 * r2 + k2 * r2.square()
    xy = x * y
    xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x.square())
    yd = y * radial + p1 * (r2 + 2.0 * y.square()) + 2.0 * p2 * xy
    return fx * xd + cx, fy * yd + cy


def _project_equidistant(
    x: torch.Tensor,
    y: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    k3: torch.Tensor,
    k4: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xy = torch.sqrt(x.square() + y.square() + 1e-12)
    theta = torch.atan2(xy, torch.ones_like(xy))
    t2 = theta.square()
    theta_d = theta * (
        1.0 + k1 * t2 + k2 * t2.square()
        + k3 * t2.pow(3) + k4 * t2.pow(4)
    )
    scale = theta_d / xy.clamp_min(1e-6)
    return fx * x * scale + cx, fy * y * scale + cy


def _unproject_points(
    pixels: torch.Tensor,
    k: torch.Tensor,
    model: str,
    distortion: torch.Tensor,
) -> torch.Tensor:
    fx = k[:, 0, 0].reshape(-1, 1, 1)
    fy = k[:, 1, 1].reshape(-1, 1, 1)
    cx = k[:, 0, 2].reshape(-1, 1, 1)
    cy = k[:, 1, 2].reshape(-1, 1, 1)
    mx = (pixels[:, 0:1] - cx) / fx
    my = (pixels[:, 1:2] - cy) / fy
    if model == "equidistant":
        x, y = _undistort_equidistant(
            mx, my,
            distortion[:, 0].reshape(-1, 1, 1),
            distortion[:, 1].reshape(-1, 1, 1),
            distortion[:, 2].reshape(-1, 1, 1),
            distortion[:, 3].reshape(-1, 1, 1),
        )
    else:
        x, y = _undistort_radtan(
            mx, my,
            distortion[:, 0].reshape(-1, 1, 1),
            distortion[:, 1].reshape(-1, 1, 1),
            distortion[:, 2].reshape(-1, 1, 1),
            distortion[:, 3].reshape(-1, 1, 1),
        )
    return torch.cat([x, y, torch.ones_like(x)], dim=1)


def _project_points(
    cam: torch.Tensor,
    k: torch.Tensor,
    model: str,
    distortion: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    z = cam[:, 2:3]
    x = cam[:, 0:1] / z.clamp_min(1e-6)
    y = cam[:, 1:2] / z.clamp_min(1e-6)
    fx = k[:, 0, 0].reshape(-1, 1, 1)
    fy = k[:, 1, 1].reshape(-1, 1, 1)
    cx = k[:, 0, 2].reshape(-1, 1, 1)
    cy = k[:, 1, 2].reshape(-1, 1, 1)
    if model == "equidistant":
        u, v = _project_equidistant(
            x, y, fx, fy, cx, cy,
            distortion[:, 0].reshape(-1, 1, 1),
            distortion[:, 1].reshape(-1, 1, 1),
            distortion[:, 2].reshape(-1, 1, 1),
            distortion[:, 3].reshape(-1, 1, 1),
        )
    else:
        u, v = _project_radtan(
            x, y, fx, fy, cx, cy,
            distortion[:, 0].reshape(-1, 1, 1),
            distortion[:, 1].reshape(-1, 1, 1),
            distortion[:, 2].reshape(-1, 1, 1),
            distortion[:, 3].reshape(-1, 1, 1),
        )
    return u, v


def warp_with_camera(
    source: torch.Tensor,
    depth: torch.Tensor,
    k: torch.Tensor,
    transform: torch.Tensor,
    model: str,
    distortion: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Warp with a radtan or equidistant camera model."""
    batch, _, height, width = source.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=source.device, dtype=source.dtype),
        torch.arange(width, device=source.device, dtype=source.dtype),
        indexing="ij",
    )
    pixels = torch.stack([x.reshape(-1), y.reshape(-1)], dim=0)
    pixels = pixels.unsqueeze(0).repeat(batch, 1, 1)
    rays = _unproject_points(pixels, k, model, distortion)
    cam = rays * depth.reshape(batch, 1, -1)
    cam_h = torch.cat([cam, torch.ones_like(cam[:, :1])], dim=1)
    source_cam = torch.bmm(transform, cam_h)[:, :3]
    u, v = _project_points(source_cam, k, model, distortion)
    z = source_cam[:, 2:3]
    u = u.reshape(batch, height, width)
    v = v.reshape(batch, height, width)
    valid = (
        (z[:, 0].reshape(batch, height, width) > 1e-4)
        & (u >= 0)
        & (u <= width - 1)
        & (v >= 0)
        & (v <= height - 1)
    )
    grid = torch.stack(
        [
            2.0 * u / max(width - 1, 1) - 1.0,
            2.0 * v / max(height - 1, 1) - 1.0,
        ],
        dim=-1,
    )
    warped = F.grid_sample(
        source, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return warped, valid.unsqueeze(1).to(source.dtype)


def warp_cross_camera(
    source: torch.Tensor,
    depth: torch.Tensor,
    target_k: torch.Tensor,
    source_k: torch.Tensor,
    transform: torch.Tensor,
    model: str,
    target_distortion: torch.Tensor,
    source_distortion: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Warp a source image into the target camera of a calibrated rig."""
    batch, _, height, width = source.shape
    y, x = torch.meshgrid(
        torch.arange(
            height,
            device=source.device,
            dtype=source.dtype,
        ),
        torch.arange(
            width,
            device=source.device,
            dtype=source.dtype,
        ),
        indexing="ij",
    )
    pixels = torch.stack(
        [x.reshape(-1), y.reshape(-1)],
        dim=0,
    ).unsqueeze(0).repeat(batch, 1, 1)
    rays = _unproject_points(
        pixels,
        target_k,
        model,
        target_distortion,
    )
    cam = rays * depth.reshape(batch, 1, -1)
    cam_h = torch.cat(
        [cam, torch.ones_like(cam[:, :1])],
        dim=1,
    )
    source_cam = torch.bmm(transform, cam_h)[:, :3]
    u, v = _project_points(
        source_cam,
        source_k,
        model,
        source_distortion,
    )
    z = source_cam[:, 2:3]
    u = u.reshape(batch, height, width)
    v = v.reshape(batch, height, width)
    valid = (
        (z[:, 0].reshape(batch, height, width) > 1e-4)
        & (u >= 0)
        & (u <= width - 1)
        & (v >= 0)
        & (v <= height - 1)
    )
    grid = torch.stack(
        [
            2.0 * u / max(width - 1, 1) - 1.0,
            2.0 * v / max(height - 1, 1) - 1.0,
        ],
        dim=-1,
    )
    warped = F.grid_sample(
        source,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return warped, valid.unsqueeze(1).to(source.dtype)
