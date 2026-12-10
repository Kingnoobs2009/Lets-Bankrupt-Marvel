"""Inference-only RRDB x2 architecture compatible with the upstream checkpoint.

Adapted from BasicSR rrdbnet_arch.py at commit
8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a (Apache-2.0).
See licenses/BasicSR-LICENSE.txt and licenses/NOTICE.md. Training initializers
and the registry are removed; every parameter must be loaded strictly.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        for index in range(1, 6):
            incoming = num_feat + (index - 1) * num_grow_ch
            outgoing = num_feat if index == 5 else num_grow_ch
            setattr(self, f'conv{index}', nn.Conv2d(incoming, outgoing, 3, 1, 1))
        self.lrelu = nn.LeakyReLU(negative_slope=.2, inplace=True)

    def forward(self, image):
        features = [image]
        for index in range(1, 5):
            features.append(self.lrelu(getattr(self, f'conv{index}')(torch.cat(features, 1))))
        return image + .2 * self.conv5(torch.cat(features, 1))


class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, image):
        return image + .2 * self.rdb3(self.rdb2(self.rdb1(image)))


class RRDBNetX2(nn.Module):
    """Fixed geometry of RealESRGAN_x2plus; not a training entry point."""
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(12, 64, 3, 1, 1)
        self.body = nn.Sequential(*(RRDB() for _ in range(23)))
        self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=.2, inplace=True)

    def forward(self, image):
        features = self.conv_first(F.pixel_unshuffle(image, 2))
        features = features + self.conv_body(self.body(features))
        features = self.lrelu(self.conv_up1(F.interpolate(features, scale_factor=2, mode='nearest')))
        features = self.lrelu(self.conv_up2(F.interpolate(features, scale_factor=2, mode='nearest')))
        return self.conv_last(self.lrelu(self.conv_hr(features)))
