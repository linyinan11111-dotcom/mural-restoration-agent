# -*- coding: utf-8 -*-
"""Compact mural networks trained inside the 2.0 project.

MuralInpaintNet restores texture inside a mask, usually starting from a
Telea/colour-match guidance image so it can put grain back instead of
smearing. DamageRefineNet re-labels mid-tone stains / soft weathering that
the residual rules often call paint loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
        )
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.block(x) + self.skip(x))


class MuralInpaintNet(nn.Module):
    """4-channel input (guidance RGB + mask) → residual RGB."""

    def __init__(self, base: int = 48):
        super().__init__()
        self.base = base
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.stem = ConvBlock(4, c1)
        self.down1 = ConvBlock(c1, c2, stride=2)
        self.down2 = ConvBlock(c2, c3, stride=2)
        self.down3 = ConvBlock(c3, c4, stride=2)
        self.body = nn.Sequential(*[ConvBlock(c4, c4) for _ in range(4)])
        self.up3 = ConvBlock(c4 + c3, c3)
        self.up2 = ConvBlock(c3 + c2, c2)
        self.up1 = ConvBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 3, 3, padding=1)

    def forward(self, guide: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        x = torch.cat([guide, mask], dim=1)
        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        b = self.body(s4)
        u3 = self.up3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], 1))
        u2 = self.up2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        residual = torch.tanh(self.head(u1))
        return (guide + residual).clamp(0, 1)


class DamageRefineNet(nn.Module):
    """RGB + residual prior → 8-class logits (legend ids 0–7)."""

    def __init__(self, base: int = 32, n_classes: int = 8):
        super().__init__()
        self.n_classes = n_classes
        c1, c2, c3 = base, base * 2, base * 4
        self.stem = ConvBlock(4, c1)
        self.down1 = ConvBlock(c1, c2, stride=2)
        self.down2 = ConvBlock(c2, c3, stride=2)
        self.body = ConvBlock(c3, c3)
        self.up2 = ConvBlock(c3 + c2, c2)
        self.up1 = ConvBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, n_classes, 1)

    def forward(self, image: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if residual.ndim == 3:
            residual = residual.unsqueeze(1)
        x = torch.cat([image, residual], dim=1)
        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        b = self.body(s3)
        u2 = self.up2(torch.cat([F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        return self.head(u1)
