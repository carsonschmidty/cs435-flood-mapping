"""U-Net (Ronneberger et al., 2015) for per-pixel water segmentation, and its loss.

The network takes a whole chip and returns one logit per pixel; the sigmoid of
the logit is the water probability. Batch normalization and same-padding
convolutions are the only departures from the original paper, so the output
has the same height and width as the input.

Inputs are expected standardized per band (zero mean, unit variance over the
training chips), with missing pixels set to 0. Missing and unlabeled pixels
are kept out of the loss by the `valid` mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by batch norm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """U-Net with `depth` downsampling steps. Input height and width must divide by 2**depth.

    in_channels is 2 for Sentinel-1 only (VV, VH) and 15 with the 13 Sentinel-2 bands.
    The encoder doubles the channel count at every step, from base_channels up
    to base_channels * 2**depth at the bottleneck.
    """

    def __init__(self, in_channels: int = 2, base_channels: int = 32, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        widths = [base_channels * 2**i for i in range(depth + 1)]
        self.depth = depth
        self.encoders = nn.ModuleList(
            ConvBlock(c_in, c_out) for c_in, c_out in zip([in_channels, *widths[:-2]], widths[:-1])
        )
        self.bottleneck = ConvBlock(widths[-2], widths[-1])
        self.dropout = nn.Dropout2d(dropout)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(c_in, c_out, 2, stride=2) for c_in, c_out in zip(widths[:0:-1], widths[-2::-1])
        )
        self.decoders = nn.ModuleList(ConvBlock(2 * c, c) for c in widths[-2::-1])
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2**self.depth or x.shape[-1] % 2**self.depth:
            raise ValueError(f"input size {tuple(x.shape[-2:])} must be divisible by {2**self.depth}")
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)  # kept at full detail for the decoder
            x = F.max_pool2d(x, 2)
        x = self.dropout(self.bottleneck(x))
        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = decoder(torch.cat([upsample(x), skip], dim=1))
        return self.head(x)


def masked_bce_dice(
    logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, pos_weight: float = 1.0, dice_weight: float = 0.5
) -> torch.Tensor:
    """Binary cross-entropy plus soft Dice loss over valid pixels only.

    logits, target and valid all have shape (N, H, W). Cross-entropy gives
    well-behaved probabilities; Dice counters the water/non-water imbalance and
    tracks IoU, the metric the model is selected on.
    """
    valid = valid.float()
    n_valid = valid.sum().clamp(min=1.0)
    weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight, reduction="none")
    bce = (bce * valid).sum() / n_valid

    prob = torch.sigmoid(logits) * valid
    truth = target * valid
    intersection = (prob * truth).sum()
    dice = 1 - (2 * intersection + 1.0) / (prob.sum() + truth.sum() + 1.0)
    return (1 - dice_weight) * bce + dice_weight * dice
