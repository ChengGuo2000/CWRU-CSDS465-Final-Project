"""EEGNet-8,2 from Lawhern et al., adapted to the saved 500-sample EEG CSVs.

F1=8, depth multiplier D=2, F2=16; temporal kernel 32 (SMR / 4Hz highpass),
separable 16, average pooling 4 then 8. Paper: https://arxiv.org/pdf/1611.08024
Outputs logits (no softmax) for PyTorch cross-entropy loss.
"""
import torch
from torch import nn
from training_common import main, N_CHANNELS, NUM_CLASSES


class EEGNet82(nn.Module):
    def __init__(self, n_times, dropout=0.5):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.ZeroPad2d((15, 16, 0, 0)),
            nn.Conv2d(1, 8, kernel_size=(1, 32), bias=False),
            nn.BatchNorm2d(8),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=(N_CHANNELS, 1), groups=8, bias=False),
            nn.BatchNorm2d(16), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(16, 16, kernel_size=(1, 16), groups=16, bias=False),
            nn.Conv2d(16, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
        )
        with torch.no_grad():
            a = self.features(torch.zeros(1, 1, N_CHANNELS, n_times)).numel()
        self.classifier = nn.Linear(a, NUM_CLASSES)

    def features(self, x):
        return self.separable(self.spatial(self.temporal(x)))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

    @torch.no_grad()
    def constrain_weights(self):
        # Max norms for spatial filters and classifier as in the reference paper.
        spatial = self.spatial[0].weight
        spatial.mul_((1.0 / spatial.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12))
                     .clamp(max=1.0).view(-1,1,1,1))
        linear = self.classifier.weight
        linear.mul_((0.25 / linear.norm(dim=1, keepdim=True).clamp_min(1e-12))
                    .clamp(max=1.0))


if __name__ == '__main__':
    main(lambda n: EEGNet82(n), 'eegnet', 'EEGNet-8,2 (Lawhern)',
         'F1=8, D=2, F2=16, temporal kernel 32 (SMR), depthwise/separable conv')
