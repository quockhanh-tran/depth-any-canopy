"""U-Net for continuous canopy height prediction from 12 Sentinel-2 bands."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34


def decoder_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class UNetResNet34(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        encoder = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        stem = nn.Conv2d(12, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            # Preserve the RGB response when the input repeats the same triplet.
            with torch.no_grad():
                stem.weight.copy_(encoder.conv1.weight.repeat(1, 4, 1, 1) / 4)
        self.stem = nn.Sequential(stem, encoder.bn1, encoder.relu)
        self.stage1 = nn.Sequential(encoder.maxpool, encoder.layer1)
        self.stage2 = encoder.layer2
        self.stage3 = encoder.layer3
        self.stage4 = encoder.layer4
        self.decoder = nn.ModuleList([
            decoder_block(512 + 256, 256),
            decoder_block(256 + 128, 128),
            decoder_block(128 + 64, 64),
            decoder_block(64 + 64, 32),
        ])
        self.head = nn.Sequential(decoder_block(32, 16), nn.Conv2d(16, 1, 1))

    def forward(self, image):
        stem = self.stem(image)
        x1 = self.stage1(stem)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x = self.stage4(x3)
        # Match each skip exactly since the shared 518px input is not divisible by 32.
        for block, skip in zip(self.decoder, (x3, x2, x1, stem)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(x).squeeze(1)
