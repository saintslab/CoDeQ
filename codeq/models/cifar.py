"""Custom CIFAR CNNs used by the shared model factory."""
import torch.nn.functional as F
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.pad = planes // 4 if stride != 1 or in_planes != planes else 0

    def shortcut(self, x):
        if self.pad == 0:
            return x
        return F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, self.pad, self.pad))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet20(nn.Module):
    """Local CIFAR ResNet-20 implementation with option-A shortcuts.

    Architecture: He et al., Deep Residual Learning for Image Recognition
    (CVPR 2016), https://arxiv.org/abs/1512.03385.
    Matches the option-A architecture in Yerlan Idelbayev's reference:
    https://github.com/akamaster/pytorch_resnet_cifar10/blob/d5489e8995e81e91ce6b1d69dcc98ad579b0b153/resnet.py

    Stage changes subsample and zero-pad the shortcut. The final pooling uses
    adaptive average pooling; GETA and SQL's released models instead use
    learned projection shortcuts.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        blocks, in_planes = [], 16
        for planes, stride in [(16, 1), (32, 2), (64, 2)]:
            stage = []
            for s in [stride, 1, 1]:
                stage.append(BasicBlock(in_planes, planes, s))
                in_planes = planes
            blocks.append(nn.Sequential(*stage))
        self.layer1, self.layer2, self.layer3 = blocks
        self.linear = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer3(self.layer2(self.layer1(out)))
        return self.linear(F.adaptive_avg_pool2d(out, 1).flatten(1))


class VGG7(nn.Module):
    """Local VGG7-128 implementation following the TWN/Bayesian Bits architecture.

    Architecture: Li and Liu, Ternary Weight Networks (2016), section 4.2:
    https://arxiv.org/abs/1605.04711v1
    Bayesian Bits (van Baalen et al., NeurIPS 2020) reference implementation:
    https://github.com/Qualcomm-AI-research/BayesianBits/blob/fb04b6fd9680b4269b7b5d6da150d73f4b1973ca/benchmarks/image_net/models/cifar_models.py

    Six convolutions use widths 128/128, 256/256, and 512/512, with three
    max-pools. For 32x32 inputs, the classifier flattens 512x4x4 features into
    an 8192 -> 1024 -> num_classes head with hidden batch normalization and
    ReLU. Conv/Linear layers retain their biases and use CoDeQ quantization.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        layers, in_channels = [], 3
        for out_channels in [128, 128, "M", 256, 256, "M", 512, 512, "M"]:
            if out_channels == "M":
                layers.append(nn.MaxPool2d(2))
                continue
            layers += [nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 4 * 4, 1024), nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True), nn.Linear(1024, num_classes),
        )
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))
