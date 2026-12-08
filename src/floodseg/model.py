"""A small U-Net for 2-band SAR input and 2 output classes (0 = not water, 1 = water)."""

import torch
from torch import nn


class DoubleConv(nn.Sequential):
    """(3x3 convolution -> batch normalisation -> ReLU) twice. Keeps height and width."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Encoder: 4 times (DoubleConv, then 2x2 max-pooling halves the size).
    Bottleneck: DoubleConv at 1/16 of the input size.
    Decoder: 4 times (2x2 transposed convolution doubles the size, concatenate the
    encoder features of the same size = skip connection, DoubleConv).
    Head: 1x1 convolution -> one score per class and pixel.

    Input height and width must be divisible by 16 (512 and 256 are).
    """

    def __init__(self, in_channels=2, num_classes=2, base=16):
        super().__init__()
        ch = [base * 2**i for i in range(5)]  # base=16 -> 16, 32, 64, 128, 256
        self.encoders = nn.ModuleList(
            [DoubleConv(in_channels, ch[0])] + [DoubleConv(ch[i], ch[i + 1]) for i in range(3)]
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(ch[3], ch[4])
        self.upsamples = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(4)])
        self.decoders = nn.ModuleList([DoubleConv(2 * ch[i], ch[i]) for i in range(4)])
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for i in reversed(range(4)):
            x = self.upsamples[i](x)
            x = self.decoders[i](torch.cat([skips[i], x], dim=1))
        return self.head(x)