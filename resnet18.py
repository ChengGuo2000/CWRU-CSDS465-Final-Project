"""Full-width torchvision ResNet-18 adapted to 22-channel motor-imagery EEG.

The input stem matches the earlier Colab baseline; it is NOT the narrow 'slim'
variant. Train/evaluate via the shared fixed-CSV experiment harness.
"""
from torch import nn
from torchvision.models import resnet18
from training_common import main, NUM_CLASSES


def build_model(n_times):
    # Keep all four ResNet-18 stages and standard 64/128/256/512 widths.
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(3, 7), stride=(1, 2),
                            padding=(1, 3), bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


if __name__ == '__main__':
    main(build_model, 'resnet18', 'ResNet-18 (full-width, EEG-adapted)',
         'ResNet-18 with a (3,7) single-input EEG stem and no initial max pool')
