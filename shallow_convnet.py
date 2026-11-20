"""Schirrmeister et al. FBCSP-inspired Shallow ConvNet (Figure 2).

Temporal 25-sample filters, spatial filters across all electrodes, square,
mean pooling (75/15), then log. Custom activations use float32 for stability.
Paper: https://arxiv.org/pdf/1703.05051
"""
import torch
from torch import nn
from training_common import main, N_CHANNELS, NUM_CLASSES


class Square(nn.Module):
    def forward(self, x):
        return x.float().square()


class SafeLog(nn.Module):
    def forward(self, x):
        return torch.log(x.float().clamp_min(1e-6))


class ShallowConvNet(nn.Module):
    def __init__(self, n_times, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 40, kernel_size=(1, 25), bias=True),
            nn.Conv2d(40, 40, kernel_size=(N_CHANNELS, 1), bias=False),
            nn.BatchNorm2d(40),
            Square(),
            nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15)),
            SafeLog(), nn.Dropout(dropout),
        )
        with torch.no_grad():
            was_training = self.features.training
            self.features.eval()
            f = self.features(torch.zeros(1, 1, N_CHANNELS, n_times)).numel()
            self.features.train(was_training)
        self.classifier = nn.Linear(f, NUM_CLASSES)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


if __name__ == '__main__':
    main(lambda n: ShallowConvNet(n), 'shallow_convnet', 'Shallow ConvNet (Schirrmeister)',
         '40 temporal/spatial filters; square -> mean pool 75/15 -> log')
