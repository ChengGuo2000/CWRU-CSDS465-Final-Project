"""1M-Conv: EEG-informed residual CNN (target ~1 million parameters).

CSDS 465, four-class motor-imagery EEG classification.

Input: [batch, 1, 22 EEG channels, time] from the *existing* fixed CSV files.
Uses the unchanged ``training_common.main`` protocol, including: 500 fixed
training epochs, AdamW, augmentation during training only, validation-based
checkpoint selection, timing, and consistent test reports.

This is a NEW research architecture, not the published DeepConvNet or EEGNet.
Motivating design ideas:
  * Schirrmeister et al. (2017): factorized temporal / electrode-wide filtering;
    ELU and EEG-specific spatial feature extraction.
    https://arxiv.org/abs/1703.05051
  * Lawhern et al. (2018): frequency-specific depthwise spatial filters and
    economical separable temporal convolutions.
    https://arxiv.org/abs/1611.08024
  * Residual channel mixing, dilated temporal kernels, and squeeze-and-excitation
    increase capacity without a giant time-dependent fully-connected layer.

The ~1M-parameter budget is an architectural constraint, NOT a proven accuracy
advantage. Compare against all other models on the same unchanged splits.
"""

from __future__ import annotations

import torch
from torch import nn

from training_common import N_CHANNELS, NUM_CLASSES, main


class SEGate(nn.Module):
    """Feature-channel recalibration based on mean temporal response."""

    def __init__(self, expanded_channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, expanded_channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(expanded_channels, hidden, kernel_size=1),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden, expanded_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class ResidualTemporalBlock(nn.Module):
    """Expand -> depthwise dilated temporal convolution -> SE -> project.

    All convolutions act on the *time* axis after electrode-wide spatial
    filtering, so temporal translation does not get confused with scalp layout.
    """

    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float = 0.10):
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError('Residual temporal kernels must be odd')
        expanded = channels * 2
        self.branch = nn.Sequential(
            nn.Conv2d(channels, expanded, kernel_size=1, bias=False),
            nn.BatchNorm2d(expanded),
            nn.ELU(inplace=True),
            nn.Conv2d(expanded, expanded, kernel_size=(1, kernel),
                      padding=(0, dilation * (kernel // 2)),
                      dilation=(1, dilation), groups=expanded, bias=False),
            nn.BatchNorm2d(expanded),
            nn.ELU(inplace=True),
            SEGate(expanded),
            nn.Conv2d(expanded, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Dropout2d(p=dropout),
        )
        self.activation = nn.ELU(inplace=True)
        # Initially approximate the identity residual mapping, which helps
        # stabilize deeper models on small EEG datasets.
        nn.init.zeros_(self.branch[-2].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.branch(x))


class DownsampleTemporal(nn.Module):
    """Halve time resolution and increase feature channels between stages."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OneMConv(nn.Module):
    """Multi-scale EEG stem + three moderately wide residual temporal stages."""

    def __init__(self, n_times: int):
        super().__init__()
        if n_times < 64:
            raise ValueError('1M-Conv needs at least 64 EEG time samples')

        # Trainable multi-scale temporal filter bank (15/31/63 samples).
        # Preserve the electrode axis until after temporal feature extraction.
        self.temporal_banks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=(1, kernel),
                          padding=(0, kernel // 2), bias=False),
                nn.BatchNorm2d(16),
                nn.ELU(inplace=True),
            )
            for kernel in (15, 31, 63)
        ])

        # Two learned spatial patterns per temporal feature. Collapses the
        # electrode dimension only *after* preserving its physical meaning.
        self.spatial = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=(N_CHANNELS, 1),
                      groups=48, bias=False),
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(p=0.20),
        )

        # Separable temporal mixing after the spatial filter bank.
        self.fusion = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=(1, 9),
                      padding=(0, 4), groups=96, bias=False),
            nn.Conv2d(96, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ELU(inplace=True),
        )

        # Wider feature mixing than the 10k Mobile-EEG models, while keeping
        # time resolution and residual paths. RF varies through dilation.
        self.stage1 = nn.Sequential(
            ResidualTemporalBlock(128, kernel=9, dilation=1),
            ResidualTemporalBlock(128, kernel=9, dilation=2),
        )
        self.to_stage2 = DownsampleTemporal(128, 192)
        self.stage2 = nn.Sequential(
            ResidualTemporalBlock(192, kernel=9, dilation=1),
            ResidualTemporalBlock(192, kernel=9, dilation=2),
        )
        self.to_stage3 = DownsampleTemporal(192, 208)
        self.stage3 = nn.Sequential(
            ResidualTemporalBlock(208, kernel=7, dilation=1),
            ResidualTemporalBlock(208, kernel=7, dilation=2),
        )

        # Global, length-independent readout: mean (signed amplitude) and
        # log-power (sensorimotor rhythm strength), each with 208 features.
        self.feature_norm = nn.LayerNorm(416)
        self.classifier = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(416, 64),
            nn.ELU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([branch(x) for branch in self.temporal_banks], dim=1)
        x = self.spatial(x)
        x = self.fusion(x)
        x = self.stage1(x)
        x = self.stage2(self.to_stage2(x))
        x = self.stage3(self.to_stage3(x))

        # The log-power calculation is performed in FP32 for stability under
        # autocast/AMP on HPC GPUs.
        temporal_features = x.float().squeeze(2)  # [batch, 208, time]
        mean = temporal_features.mean(dim=-1)
        log_power = temporal_features.square().mean(dim=-1).clamp_min(1e-6).log()
        features = self.feature_norm(torch.cat([mean, log_power], dim=1))
        return self.classifier(features)


if __name__ == '__main__':
    main(
        OneMConv,
        '1m_conv',
        '1M-Conv (EEG-informed residual temporal CNN)',
        'Three-scale temporal stem (15/31/63), per-filter spatial EEG filters, '
        'residual dilated temporal blocks (128/192/208 channels), SE feature '
        'gating, global mean + log-power pooling',
    )
