from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from arc_depth.camera_model import warp_cross_camera
from arc_depth.mono import soft_census


class StereoFeatureEncoder(nn.Module):
    """Independent 2D encoder for one physical camera."""

    def __init__(
        self,
        feature_channels: int = 64,
        input_channels: int = 3,
    ) -> None:
        super().__init__()
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(
                input_channels,
                24,
                3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                64,
                feature_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, feature_channels),
        )

    def forward(
        self,
        image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.feature_encoder[:3](image)
        high = self.feature_encoder[3:](stem)
        return stem, high


class SeparateStereoCostVolumeNet(nn.Module):
    """Calibrated stereo cost volume with independent left/right encoders."""

    def __init__(
        self,
        num_depth_bins: int = 64,
        min_depth: float = 0.5,
        max_depth: float = 12.0,
        feature_channels: int = 64,
        hidden_channels: int = 16,
        shared_encoder: bool = False,
        input_mode: str = "rgb",
    ) -> None:
        super().__init__()
        if input_mode not in (
            "rgb",
            "rgb_census_contrast",
        ):
            raise ValueError(
                f"unsupported input_mode: {input_mode}"
            )
        self.input_mode = input_mode
        input_channels = (
            3
            if input_mode == "rgb"
            else 12
        )
        self.num_depth_bins = int(num_depth_bins)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        inverse = torch.linspace(
            1.0 / self.max_depth,
            1.0 / self.min_depth,
            self.num_depth_bins,
        )
        self.register_buffer(
            "inverse_depth_bins",
            inverse,
            persistent=False,
        )
        self.register_buffer(
            "depth_bins",
            1.0 / inverse.clamp_min(1e-8),
            persistent=False,
        )
        self.left_encoder = StereoFeatureEncoder(
            feature_channels=feature_channels,
            input_channels=input_channels,
        )
        self.right_encoder = (
            self.left_encoder
            if shared_encoder
            else StereoFeatureEncoder(
                feature_channels=feature_channels,
                input_channels=input_channels,
            )
        )
        self.cost_net = nn.Sequential(
            nn.Conv3d(2, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(4, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(
                hidden_channels,
                1,
                kernel_size=3,
                padding=1,
            ),
        )

    @staticmethod
    def _rescale_k(
        k: torch.Tensor,
        source_width: int,
        source_height: int,
        width: int,
        height: int,
    ) -> torch.Tensor:
        output = k.clone()
        scale_x = float(width) / float(source_width)
        scale_y = float(height) / float(source_height)
        output[:, 0, :] *= scale_x
        output[:, 1, :] *= scale_y
        output[:, 0, 2] += 0.5 * scale_x - 0.5
        output[:, 1, 2] += 0.5 * scale_y - 0.5
        return output

    def encode_pair(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        left_stem, left_high = self.left_encoder(
            self._augment_input(left)
        )
        right_stem, right_high = self.right_encoder(
            self._augment_input(right)
        )
        return {
            "left_stem": left_stem,
            "left_high": left_high,
            "right_stem": right_stem,
            "right_high": right_high,
        }

    def _augment_input(
        self,
        image: torch.Tensor,
    ) -> torch.Tensor:
        if self.input_mode == "rgb":
            return image
        gray = (
            0.299 * image[:, 0:1]
            + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3]
        )
        census = soft_census(gray, temperature=0.10)
        local_mean = F.avg_pool2d(
            gray,
            kernel_size=5,
            stride=1,
            padding=2,
        )
        contrast = (
            4.0
            * torch.abs(gray - local_mean)
        ).clamp(0.0, 1.0)
        return torch.cat(
            [image, census, contrast],
            dim=1,
        )

    def _match_direction(
        self,
        target_image: torch.Tensor,
        source_image: torch.Tensor,
        target_stem: torch.Tensor,
        target_high: torch.Tensor,
        source_stem: torch.Tensor,
        source_high: torch.Tensor,
        target_k: torch.Tensor,
        source_k: torch.Tensor,
        target_to_source: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = target_image.shape
        target_features = F.normalize(target_high, dim=1)
        source_features = F.normalize(source_high, dim=1)
        feature_height, feature_width = target_features.shape[-2:]
        target_small = F.avg_pool2d(target_image, 4, 4)
        source_small = F.avg_pool2d(source_image, 4, 4)
        target_k_feature = self._rescale_k(
            target_k,
            width,
            height,
            feature_width,
            feature_height,
        )
        source_k_feature = self._rescale_k(
            source_k,
            width,
            height,
            feature_width,
            feature_height,
        )
        zero_distortion = torch.zeros(
            (batch, 4),
            device=target_image.device,
            dtype=target_image.dtype,
        )
        feature_costs = []
        rgb_costs = []
        valids = []
        for depth_value in self.depth_bins:
            depth = torch.full(
                (
                    batch,
                    1,
                    feature_height,
                    feature_width,
                ),
                float(depth_value),
                device=target_image.device,
                dtype=target_image.dtype,
            )
            warped_features, valid = warp_cross_camera(
                source_features,
                depth,
                target_k_feature,
                source_k_feature,
                target_to_source,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            warped_rgb, _ = warp_cross_camera(
                source_small,
                depth,
                target_k_feature,
                source_k_feature,
                target_to_source,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            cosine = (
                target_features * warped_features
            ).sum(dim=1, keepdim=True)
            feature_cost = (1.0 - cosine).clamp(0.0, 2.0)
            rgb_cost = (
                target_small - warped_rgb
            ).abs().mean(dim=1, keepdim=True)
            invalid = 1.0 - valid
            feature_costs.append(feature_cost + invalid)
            rgb_costs.append(rgb_cost + invalid)
            valids.append(valid)
        feature_cost_volume = torch.cat(feature_costs, dim=1)
        rgb_cost_volume = torch.cat(rgb_costs, dim=1)
        cost_volume = torch.stack(
            [feature_cost_volume, rgb_cost_volume],
            dim=1,
        )
        mean = cost_volume.mean(dim=2, keepdim=True)
        std = cost_volume.std(
            dim=2,
            keepdim=True,
            unbiased=False,
        ).clamp_min(1e-4)
        normalized_cost = (cost_volume - mean) / std
        learned_logits = self.cost_net(
            normalized_cost
        ).squeeze(1)
        logits = learned_logits - 2.0 * normalized_cost.mean(dim=1)
        probabilities = torch.softmax(logits, dim=1)
        inverse_depth = (
            probabilities
            * self.inverse_depth_bins.reshape(1, -1, 1, 1)
        ).sum(dim=1, keepdim=True)
        depth = 1.0 / inverse_depth.clamp_min(1e-6)
        entropy = -(
            probabilities.clamp_min(1e-6)
            * torch.log(probabilities.clamp_min(1e-6))
        ).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(self.num_depth_bins)
        return {
            "depth": depth,
            "logits": logits,
            "probabilities": probabilities,
            "entropy": entropy,
            "cost_volume": cost_volume,
            "valid_volume": torch.cat(valids, dim=1),
            "target_stem": target_stem,
            "source_stem": source_stem,
            "target_small": target_small,
            "source_small": source_small,
            "target_k_feature": target_k_feature,
            "source_k_feature": source_k_feature,
        }

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_k: torch.Tensor,
        right_k: torch.Tensor,
        transform: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode_pair(left, right)
        return self._match_direction(
            left,
            right,
            encoded["left_stem"],
            encoded["left_high"],
            encoded["right_stem"],
            encoded["right_high"],
            left_k,
            right_k,
            transform,
        )

    def forward_bidirectional(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_k: torch.Tensor,
        right_k: torch.Tensor,
        transform: torch.Tensor,
        inverse_transform: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        left_to_right, right_to_left, _ = (
            self.forward_bidirectional_features(
                left,
                right,
                left_k,
                right_k,
                transform,
                inverse_transform,
            )
        )
        return left_to_right, right_to_left

    def forward_bidirectional_features(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_k: torch.Tensor,
        right_k: torch.Tensor,
        transform: torch.Tensor,
        inverse_transform: torch.Tensor,
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        encoded = self.encode_pair(left, right)
        left_to_right = self._match_direction(
            left,
            right,
            encoded["left_stem"],
            encoded["left_high"],
            encoded["right_stem"],
            encoded["right_high"],
            left_k,
            right_k,
            transform,
        )
        right_to_left = self._match_direction(
            right,
            left,
            encoded["right_stem"],
            encoded["right_high"],
            encoded["left_stem"],
            encoded["left_high"],
            right_k,
            left_k,
            inverse_transform,
        )
        return left_to_right, right_to_left, encoded
