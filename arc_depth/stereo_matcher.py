from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from arc_depth.camera_model import warp_cross_camera


class StereoCostVolumeNet(nn.Module):
    """From-scratch cross-camera cost volume for stereo matching."""

    def __init__(
        self,
        num_depth_bins: int = 64,
        min_depth: float = 0.5,
        max_depth: float = 12.0,
        feature_channels: int = 64,
        hidden_channels: int = 16,
    ) -> None:
        super().__init__()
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
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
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
        self.cost_net = nn.Sequential(
            nn.Conv3d(
                2,
                hidden_channels,
                3,
                padding=1,
                bias=False,
            ),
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
        self.zero_distortion = None

    def _rescale_k(
        self,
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

    def encode_multiscale(
        self,
        image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.feature_encoder[:3](image)
        high = self.feature_encoder[3:](stem)
        return stem, high

    def forward(
        self,
        target: torch.Tensor,
        source: torch.Tensor,
        target_k: torch.Tensor,
        source_k: torch.Tensor,
        source_transform: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = target.shape
        left_stem, left_raw_features = self.encode_multiscale(
            target
        )
        right_stem, right_raw_features = self.encode_multiscale(
            source
        )
        left_features = F.normalize(
            left_raw_features,
            dim=1,
        )
        right_features = F.normalize(
            right_raw_features,
            dim=1,
        )
        feature_height, feature_width = left_features.shape[-2:]
        left_small = F.avg_pool2d(
            target,
            kernel_size=4,
            stride=4,
        )
        right_small = F.avg_pool2d(
            source,
            kernel_size=4,
            stride=4,
        )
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
            device=target.device,
            dtype=target.dtype,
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
                device=target.device,
                dtype=target.dtype,
            )
            warped_features, valid = warp_cross_camera(
                right_features,
                depth,
                target_k_feature,
                source_k_feature,
                source_transform,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            warped_rgb, _ = warp_cross_camera(
                right_small,
                depth,
                target_k_feature,
                source_k_feature,
                source_transform,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            cosine = (
                left_features * warped_features
            ).sum(dim=1, keepdim=True)
            feature_cost = (1.0 - cosine).clamp(0.0, 2.0)
            rgb_cost = (
                left_small - warped_rgb
            ).abs().mean(dim=1, keepdim=True)
            invalid = 1.0 - valid
            feature_costs.append(feature_cost + invalid)
            rgb_costs.append(rgb_cost + invalid)
            valids.append(valid)
        feature_cost_volume = torch.cat(
            feature_costs,
            dim=1,
        )
        rgb_cost_volume = torch.cat(
            rgb_costs,
            dim=1,
        )
        cost_volume = torch.stack(
            [feature_cost_volume, rgb_cost_volume],
            dim=1,
        )
        mean = cost_volume.mean(
            dim=2,
            keepdim=True,
        )
        std = cost_volume.std(
            dim=2,
            keepdim=True,
            unbiased=False,
        ).clamp_min(1e-4)
        normalized_cost = (cost_volume - mean) / std
        learned_logits = self.cost_net(
            normalized_cost
        ).squeeze(1)
        logits = learned_logits - 2.0 * normalized_cost.mean(
            dim=1,
        )
        probabilities = torch.softmax(logits, dim=1)
        inverse_depth = (
            probabilities
            * self.inverse_depth_bins.reshape(
                1,
                -1,
                1,
                1,
            )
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
            "target_stem": left_stem,
            "source_stem": right_stem,
        }


class StereoCostVolumeRefiner(nn.Module):
    """High-resolution local cost-volume refinement on frozen stereo features."""

    def __init__(
        self,
        base_config: dict,
        num_offsets: int = 17,
        half_width: int = 8,
    ) -> None:
        super().__init__()
        self.base_config = {
            "num_depth_bins": int(
                base_config.get("num_depth_bins", 64)
            ),
            "min_depth": float(
                base_config.get("min_depth", 0.5)
            ),
            "max_depth": float(
                base_config.get("max_depth", 12.0)
            ),
        }
        self.base = StereoCostVolumeNet(
            num_depth_bins=self.base_config[
                "num_depth_bins"
            ],
            min_depth=self.base_config["min_depth"],
            max_depth=self.base_config["max_depth"],
        )
        self.num_offsets = int(num_offsets)
        self.half_width = int(half_width)
        self.register_buffer(
            "offset_grid",
            torch.arange(
                -self.half_width,
                self.half_width + 1,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.local_cost_net = nn.Sequential(
            nn.Conv3d(2, 12, 3, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.SiLU(inplace=True),
            nn.Conv3d(12, 12, 3, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.SiLU(inplace=True),
            nn.Conv3d(12, 1, 3, padding=1),
        )
        nn.init.zeros_(self.local_cost_net[-1].weight)
        nn.init.zeros_(self.local_cost_net[-1].bias)

        def block(
            in_channels: int,
            out_channels: int,
        ) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(
                    min(8, out_channels),
                    out_channels,
                ),
                nn.SiLU(inplace=True),
            )

        self.decoder_stem = block(31, 32)
        self.decoder_down1 = block(32, 64)
        self.decoder_down2 = block(64, 96)
        self.decoder_up1 = block(96 + 64, 64)
        self.decoder_up2 = block(64 + 32, 32)
        self.decoder_out = nn.Conv2d(32, 2, 1)
        nn.init.zeros_(self.decoder_out.weight)
        nn.init.zeros_(self.decoder_out.bias)
        self.freeze_base = True

    def freeze_encoder(self) -> None:
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

    def forward(
        self,
        target: torch.Tensor,
        source: torch.Tensor,
        target_k: torch.Tensor,
        source_k: torch.Tensor,
        target_to_source: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        coarse = self.base(
            target,
            source,
            target_k,
            source_k,
            target_to_source,
        )
        batch, _, height, width = target.shape
        half_height = (height + 1) // 2
        half_width = (width + 1) // 2
        target_k_half = self.base._rescale_k(
            target_k,
            width,
            height,
            half_width,
            half_height,
        )
        source_k_half = self.base._rescale_k(
            source_k,
            width,
            height,
            half_width,
            half_height,
        )
        left_stem = coarse["target_stem"]
        right_stem = coarse["source_stem"]
        left_small = F.avg_pool2d(target, 2, 2)
        right_small = F.avg_pool2d(source, 2, 2)
        coarse_depth_half = F.interpolate(
            coarse["depth"],
            size=(half_height, half_width),
            mode="bilinear",
            align_corners=False,
        )
        inverse_min = 1.0 / self.base_config["max_depth"]
        inverse_max = 1.0 / self.base_config["min_depth"]
        bin_step = (
            inverse_max - inverse_min
        ) / max(self.base_config["num_depth_bins"] - 1, 1)
        coarse_inverse = 1.0 / coarse_depth_half.clamp_min(1e-5)
        zero_distortion = torch.zeros(
            (batch, 4),
            device=target.device,
            dtype=target.dtype,
        )
        feature_costs = []
        rgb_costs = []
        valid_costs = []
        for offset in self.offset_grid:
            candidate_inverse = (
                coarse_inverse + float(offset) * bin_step
            ).clamp(inverse_min, inverse_max)
            candidate_depth = 1.0 / candidate_inverse.clamp_min(
                1e-6
            )
            warped_stem, valid = warp_cross_camera(
                right_stem,
                candidate_depth,
                target_k_half,
                source_k_half,
                target_to_source,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            warped_rgb, _ = warp_cross_camera(
                right_small,
                candidate_depth,
                target_k_half,
                source_k_half,
                target_to_source,
                "radtan",
                zero_distortion,
                zero_distortion,
            )
            cosine = (
                F.normalize(left_stem, dim=1)
                * F.normalize(warped_stem, dim=1)
            ).sum(dim=1, keepdim=True)
            feature_cost = (1.0 - cosine).clamp(0.0, 2.0)
            rgb_cost = (
                left_small - warped_rgb
            ).abs().mean(dim=1, keepdim=True)
            invalid = 1.0 - valid
            feature_costs.append(feature_cost + invalid)
            rgb_costs.append(rgb_cost + invalid)
            valid_costs.append(valid)
        local_cost = torch.stack(
            [
                torch.cat(feature_costs, dim=1),
                torch.cat(rgb_costs, dim=1),
            ],
            dim=1,
        )
        mean = local_cost.mean(dim=2, keepdim=True)
        std = local_cost.std(
            dim=2,
            keepdim=True,
            unbiased=False,
        ).clamp_min(1e-4)
        normalized_cost = (local_cost - mean) / std
        learned_logits = self.local_cost_net(
            normalized_cost
        ).squeeze(1)
        local_logits = (
            learned_logits
            - 0.25 * normalized_cost.mean(dim=1)
        )
        probabilities = torch.softmax(local_logits, dim=1)
        expected_offset = (
            probabilities
            * self.offset_grid.reshape(1, -1, 1, 1)
        ).sum(dim=1, keepdim=True)
        entropy = -(
            probabilities.clamp_min(1e-6)
            * torch.log(probabilities.clamp_min(1e-6))
        ).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(self.num_offsets)
        visibility = (1.0 - entropy).clamp(0.0, 1.0)

        initial_inverse = (
            coarse_inverse + expected_offset * bin_step
        ).clamp(inverse_min, inverse_max)
        coarse_inverse_normalized = (
            initial_inverse - inverse_min
        ) / max(inverse_max - inverse_min, 1e-6)
        decoder_input = torch.cat(
            [
                left_small,
                F.normalize(left_stem, dim=1),
                coarse_inverse_normalized,
                expected_offset / max(float(self.half_width), 1.0),
                entropy,
                visibility,
            ],
            dim=1,
        )
        f0 = self.decoder_stem(decoder_input)
        f1 = self.decoder_down1(
            F.avg_pool2d(f0, 2, 2)
        )
        f2 = self.decoder_down2(
            F.avg_pool2d(f1, 2, 2)
        )
        up1 = F.interpolate(
            f2,
            size=f1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        up1 = self.decoder_up1(torch.cat([up1, f1], dim=1))
        up2 = F.interpolate(
            up1,
            size=f0.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        up2 = self.decoder_up2(torch.cat([up2, f0], dim=1))
        residual = self.decoder_out(up2)
        refined_inverse = (
            initial_inverse
            + 0.5 * bin_step * torch.tanh(residual[:, :1])
        ).clamp(inverse_min, inverse_max)
        refined_depth = 1.0 / refined_inverse.clamp_min(1e-6)
        refined_visibility = torch.sigmoid(
            residual[:, 1:2]
        )
        return {
            **coarse,
            "depth": refined_depth,
            "coarse_depth_half": coarse_depth_half,
            "coarse_depth": coarse["depth"],
            "visibility": refined_visibility,
            "cost_visibility": visibility,
            "entropy": entropy,
            "local_cost": local_cost,
            "normalized_cost": normalized_cost,
            "local_probabilities": probabilities,
            "expected_offset": expected_offset,
            "target_stem": left_stem,
            "source_stem": right_stem,
            "target_small": left_small,
            "source_small": right_small,
            "target_k_half": target_k_half,
            "source_k_half": source_k_half,
            "half_size": torch.tensor(
                [half_height, half_width],
                device=target.device,
            ),
        }
