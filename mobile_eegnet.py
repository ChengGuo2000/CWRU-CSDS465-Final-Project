"""Proposed ~10k-parameter MobileNet-style EEG CNN.

Aggressive temporal+electrode-spanning stem, inverted residual bottlenecks,
depthwise temporal convolution, and global average pooling. This is a custom
EEG design inspired by MobileNetV2, not an exact MobileNetV2 reproduction.
"""
from torch import nn
from training_common import main, N_CHANNELS, NUM_CLASSES


class InvertedResidual(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, expansion=2):
        super().__init__()
        hidden = in_ch * expansion
        self.use_residual = (stride == 1 and in_ch == out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, hidden, (1, 3), stride=(1, stride),
                      padding=(0, 1), groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True),
            # Linear projection: no activation after this bottleneck.
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        z = self.block(x)
        return x + z if self.use_residual else z


class MobileEEGNet(nn.Module):
    def __init__(self, n_times):
        super().__init__()
        self.stem = nn.Sequential(
            # Aggressive time decimation (500 -> ~250), then pool (-> ~62).
            nn.Conv2d(1, 8, (1, 15), stride=(1, 2), padding=(0, 7), bias=False),
            nn.BatchNorm2d(8), nn.ReLU6(inplace=True),
            # Full-electrode spatial mixing: [22 electrodes] -> [1 electrode].
            nn.Conv2d(8, 12, (N_CHANNELS, 1), groups=4, bias=False),
            nn.BatchNorm2d(12), nn.ReLU6(inplace=True),
            nn.AvgPool2d((1, 4)),
        )
        self.blocks = nn.Sequential(
            InvertedResidual(12, 16, stride=2),
            InvertedResidual(16, 24, stride=2),
            InvertedResidual(24, 24, stride=1),
            InvertedResidual(24, 32, stride=2),
        )
        self.head = nn.Sequential(
            nn.Conv2d(32, 40, 1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(40, NUM_CLASSES),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


if __name__ == '__main__':
    main(lambda n: MobileEEGNet(n), 'mobile_eegnet', 'MobileNet-style EEG CNN (~10k)',
         'Aggressive stem, inverted residuals, depthwise kernels, GAP')
