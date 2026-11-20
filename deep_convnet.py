"""Schirrmeister et al. Deep ConvNet (Figure 1) for 22-channel EEG.

Four convolution/pooling blocks, including a factorized temporal/spatial stem.
Kernel sizes and feature widths reflect the paper; the final linear layer adapts
to the provided number of EEG time samples (normally 500).
Paper: https://arxiv.org/pdf/1703.05051
"""
import torch
from torch import nn
from training_common import main, N_CHANNELS, NUM_CLASSES


class DeepConvNet(nn.Module):
    def __init__(self, n_times, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10), bias=True),
            nn.Conv2d(25, 25, (N_CHANNELS, 1), bias=False),
            nn.BatchNorm2d(25), nn.ELU(),
            nn.MaxPool2d((1, 3), (1, 3)), nn.Dropout(dropout),
            nn.Conv2d(25, 50, (1, 10), bias=False),
            nn.BatchNorm2d(50), nn.ELU(),
            nn.MaxPool2d((1, 3), (1, 3)), nn.Dropout(dropout),
            nn.Conv2d(50, 100, (1, 10), bias=False),
            nn.BatchNorm2d(100), nn.ELU(),
            nn.MaxPool2d((1, 3), (1, 3)), nn.Dropout(dropout),
            nn.Conv2d(100, 200, (1, 10), bias=False),
            nn.BatchNorm2d(200), nn.ELU(),
            nn.MaxPool2d((1, 3), (1, 3)), nn.Dropout(dropout),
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
    main(lambda n: DeepConvNet(n), 'deep_convnet', 'Deep ConvNet (Schirrmeister)',
         '25/50/100/200 filters, temporal kernel 10, max pool 3, ELU')
