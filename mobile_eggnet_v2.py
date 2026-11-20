"""Mobile-EEGNet-v2: ~10k-parameter, EEG-informed compact CNN.

Input: [batch, 1, 22 electrodes, time]. Uses the SAME fixed CSV files,
optimizer, augmentation, 500 full epochs, best-validation checkpoint and
reporting as the other CSDS 465 models in training_common.py.

Design motivation (not a reproduction of a published named architecture):
  - Multi-scale temporal filters capture sensorimotor rhythms at different scales.
  - EEGNet-inspired *per-filter* electrode-spanning depthwise spatial filtering.
  - Separable temporal feature fusion, retaining substantial time resolution.
  - One MobileNetV2-style inverted residual, with a linear projection.
  - Signed global mean plus Schirrmeister-inspired log-power pooling before
    a tiny four-way classification head.

This is a candidate architecture, not a claimed empirical improvement. Its
performance must be measured on held-out validation/test CSVs.
"""

import torch
from torch import nn

from training_common import main, N_CHANNELS, NUM_CLASSES


class InvertedTemporalResidual(nn.Module):
    """Low-cost residual temporal mixer with dilation and linear projection."""

    def __init__(self, channels: int = 32, expand: int = 2):
        super().__init__()
        hidden = channels * expand
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(1, 9),
                      padding=(0, 8), dilation=(1, 2),
                      groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve the thin residual bottleneck; do not activate after projection.
        return x + self.body(x)


class MobileEGGNetV2(nn.Module):
    """Compact multi-scale temporal/spatial EEG CNN (~10,316 parameters)."""

    def __init__(self, n_times: int):
        super().__init__()
        if n_times < 32:
            raise ValueError('This architecture expects at least 32 EEG samples')

        # Three learnable temporal filter banks; preserve 250-Hz detail initially.
        self.temporal_banks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(1, k),
                          padding=(0, k // 2), bias=False),
                nn.BatchNorm2d(8),
            )
            for k in (25, 51, 101)
        ])

        # EEG-specific depthwise electrode filter for each temporal feature.
        # [B, 24, 22, T] -> [B, 48, 1, T], then downsample T by only 4.
        self.spatial = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=(N_CHANNELS, 1),
                      groups=24, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(p=0.25),
        )

        # Cheap depthwise temporal convolution followed by 1x1 channel mixing.
        self.temporal_fusion = nn.Sequential(
            nn.Conv2d(48, 48, kernel_size=(1, 15),
                      padding=(0, 7), groups=48, bias=False),
            nn.Conv2d(48, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 2)),
            nn.Dropout(p=0.25),
        )

        self.temporal_residual = InvertedTemporalResidual(32, expand=2)

        # Two complementary summaries: signed activation and log-bandpower.
        # Averaging (not flattening) makes the number of weights independent
        # of input length and keeps inference memory low.
        self.feature_norm = nn.LayerNorm(64)
        self.head_dropout = nn.Dropout(p=0.25)
        self.classifier = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([bank(x) for bank in self.temporal_banks], dim=1)
        x = self.spatial(x)
        x = self.temporal_fusion(x)
        x = self.temporal_residual(x)

        # Accumulate power in FP32 to keep the log numerically stable with AMP.
        z = x.float().squeeze(2)      # [B, 32, T']
        signed_mean = z.mean(dim=-1)
        log_power = z.square().mean(dim=-1).clamp_min(1e-6).log()
        pooled = torch.cat((signed_mean, log_power), dim=1)
        pooled = self.head_dropout(self.feature_norm(pooled))
        return self.classifier(pooled)


if __name__ == '__main__':
    main(
        MobileEGGNetV2,
        'mobile_eggnet_v2',
        'Mobile-EEGNet-v2 (multi-scale EEG CNN, ~10k)',
        'Three temporal scales (25/51/101); EEGNet-like spatial depthwise '
        'convolution; temporal separable fusion; dilated inverted residual; '
        'signed mean + log-power pooling',
    )
