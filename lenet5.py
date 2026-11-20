"""EEG-adapted LeNet-5 baseline (not a literal original 32x32 LeNet input).

Classic 6/16 convolutional feature widths and average pooling, followed by
120/84 fully connected layers; adaptive pooling prevents a huge head for EEG.
"""
from torch import nn
from training_common import main, NUM_CLASSES


class EEGLeNet5(nn.Module):
    def __init__(self, n_times):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((1, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 6, 120), nn.Tanh(),
            nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, NUM_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == '__main__':
    main(lambda n: EEGLeNet5(n), 'lenet5', 'LeNet-5 (EEG-adapted)',
         '6/16 conv channels, average pooling, adaptive 1x6 features, 120/84 classifier')
