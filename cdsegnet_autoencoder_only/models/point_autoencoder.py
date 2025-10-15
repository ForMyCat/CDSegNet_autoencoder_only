from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.nn as nn

from ..utils.pointops import (
    farthest_point_sample,
    index_points,
    knn_indices,
    three_nn_interpolate,
)


def _ensure_tuple(values: Iterable[float], length: int) -> Sequence[float]:
    seq = tuple(values)
    if len(seq) != length:
        raise ValueError(f"Expected {length} values, got {len(seq)}")
    return seq


class FeatureMLP(nn.Module):
    """
    A compact multi-layer perceptron applied on flattened point features.
    """

    def __init__(self, channels: Sequence[int], dropout: float = 0.0) -> None:
        super().__init__()
        layers = []
        for inp, out in zip(channels[:-1], channels[1:]):
            layers.append(nn.Linear(inp, out, bias=False))
            layers.append(nn.BatchNorm1d(out))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DownsampleConfig:
    out_channels: int
    sample_ratio: float
    k_neighbors: int


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, cfg: DownsampleConfig, dropout: float = 0.0) -> None:
        super().__init__()
        if cfg.sample_ratio <= 0:
            raise ValueError("sample_ratio must be positive")
        self.sample_ratio = cfg.sample_ratio
        self.k = cfg.k_neighbors
        self.out_channels = cfg.out_channels
        self.mlp = FeatureMLP(
            [in_channels + 3, self.out_channels, self.out_channels],
            dropout=dropout,
        )

    def forward(self, points: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        points:
            (B, N, 3) tensor
        features:
            (B, N, C) tensor

        Returns
        -------
        new_points : (B, M, 3)
        new_features : (B, M, out_channels)
        """
        B, N, _ = points.shape
        M = max(1, int(self.sample_ratio * N))
        fps_idx = farthest_point_sample(points, M)  # (B, M)
        new_points = index_points(points, fps_idx)  # (B, M, 3)
        neighbor_idx = knn_indices(new_points, points, self.k)  # (B, M, k)

        grouped_points = index_points(points, neighbor_idx)  # (B, M, k, 3)
        relative = grouped_points - new_points.unsqueeze(2)
        neighbor_features = index_points(features, neighbor_idx)  # (B, M, k, C)
        grouped_feat = torch.cat([neighbor_features, relative], dim=-1)

        Bm, M_, K_, C_ = grouped_feat.shape
        grouped_feat = grouped_feat.reshape(Bm * M_ * K_, C_)
        aggregated = self.mlp(grouped_feat).reshape(Bm, M_, K_, self.out_channels)
        new_features = torch.max(aggregated, dim=2).values
        return new_points, new_features


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, k_interpolate: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        self.k = k_interpolate
        self.mlp = FeatureMLP(
            [in_channels + skip_channels, out_channels, out_channels],
            dropout=dropout,
        )

    def forward(
        self,
        coarse_points: torch.Tensor,
        coarse_features: torch.Tensor,
        fine_points: torch.Tensor,
        fine_features: torch.Tensor,
    ) -> torch.Tensor:
        interpolated = three_nn_interpolate(fine_points, coarse_points, coarse_features, k=self.k)
        if fine_features is not None:
            concat = torch.cat([interpolated, fine_features], dim=-1)
        else:
            concat = interpolated
        B, N, C = concat.shape
        refined = self.mlp(concat.reshape(B * N, C)).reshape(B, N, -1)
        return refined


class PointTransformerLikeAutoEncoder(nn.Module):
    """
    Hierarchical encoder-decoder inspired by the conditional branch of CDSegNet.
    """

    def __init__(
        self,
        num_classes: int,
        input_dim: int = 3,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        encoder_ratios: Sequence[float] = (0.5, 0.25, 0.25, 0.25),
        encoder_neighbors: Sequence[int] = (16, 16, 16, 16),
        decoder_channels: Sequence[int] = (256, 192, 128, 96),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != len(encoder_ratios) or len(encoder_channels) != len(encoder_neighbors):
            raise ValueError("Encoder configuration lengths must match")
        if len(decoder_channels) != len(encoder_channels):
            raise ValueError("Decoder channels must mirror encoder depth")

        self.num_classes = num_classes
        self.input_embed = FeatureMLP([input_dim, encoder_channels[0], encoder_channels[0]], dropout=dropout)

        self.down_blocks = nn.ModuleList()
        in_channels = encoder_channels[0]
        for out_channels, ratio, k in zip(encoder_channels, encoder_ratios, encoder_neighbors):
            cfg = DownsampleConfig(out_channels=out_channels, sample_ratio=ratio, k_neighbors=k)
            self.down_blocks.append(DownsampleBlock(in_channels, cfg, dropout=dropout))
            in_channels = out_channels

        bottleneck_dim = encoder_channels[-1]
        self.bottleneck = FeatureMLP([bottleneck_dim, bottleneck_dim, bottleneck_dim], dropout=dropout)

        self.up_blocks = nn.ModuleList()
        skip_channels_sequence = list(reversed(encoder_channels[:-1])) + [encoder_channels[0]]
        if len(skip_channels_sequence) != len(decoder_channels):
            raise ValueError("decoder_channels must match encoder depth")
        for dec_out, skip_channels in zip(decoder_channels, skip_channels_sequence):
            self.up_blocks.append(
                UpBlock(
                    in_channels=bottleneck_dim,
                    skip_channels=skip_channels,
                    out_channels=dec_out,
                    dropout=dropout,
                )
            )
            bottleneck_dim = dec_out

        self.head = nn.Sequential(
            nn.Linear(decoder_channels[-1], decoder_channels[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(decoder_channels[-1], num_classes),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        points:
            (B, N, 3) tensor of centered xyz coordinates.
        """
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("Expected input shape (B, N, 3)")

        features = self.input_embed(points.reshape(-1, 3)).reshape(points.shape[0], points.shape[1], -1)

        points_stack = [points]
        features_stack = [features]

        current_points = points
        current_features = features
        for down in self.down_blocks:
            current_points, current_features = down(current_points, current_features)
            points_stack.append(current_points)
            features_stack.append(current_features)

        features_stack[-1] = self.bottleneck(current_features.reshape(-1, current_features.shape[-1])).reshape_as(current_features)

        up_features = features_stack[-1]
        for i, up in enumerate(self.up_blocks, start=1):
            coarse_points = points_stack[-i]
            coarse_features = up_features
            fine_points = points_stack[-(i + 1)]
            fine_features = features_stack[-(i + 1)]
            up_features = up(coarse_points, coarse_features, fine_points, fine_features)
            features_stack[-(i + 1)] = up_features

        logits = self.head(up_features.reshape(-1, up_features.shape[-1])).reshape(points.shape[0], points.shape[1], -1)
        return logits
