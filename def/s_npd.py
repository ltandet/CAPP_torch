"""SNPD plug-in modules and training utilities.

This module contains the model wrapper, targeted-PGD perturbation generator,
SNPD multi-objective losses, local plug-in training routines, and an optional
genetic optimizer. Dataset construction, client partitioning, checkpoint
management, and experiment orchestration belong to the training entry point.

The implementation is designed for the project's CIFAR-style ResNet backbone
and torchvision-style ResNet backbones. Inputs are expected to be in [0, 1].
"""

from __future__ import annotations

import copy
import random
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "PlugLayer",
    "ResNetWithNPD",
    "TPGD",
    "FixedTauAttacker",
    "compute_adv_target_labels",
    "snpd_npd_forward_pass",
    "train_epoch_snpd_joint",
    "train_epoch_plug_at",
    "train_epoch_plug_at_clean",
    "train_epoch_plug_ce_only",
    "GeneticOptimizer",
]


# ---------------------------------------------------------------------------
# Plug-in and backbone wrapper
# ---------------------------------------------------------------------------

class PlugLayer(nn.Module):
    """Learnable 1x1 channel-mixing plug-in with an optional channel mask."""

    def __init__(self, in_channels: int, use_channel_mask: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=1, bias=False
        )
        with torch.no_grad():
            nn.init.eye_(self.conv.weight[:, :, 0, 0])

        self.use_channel_mask = bool(use_channel_mask)
        if self.use_channel_mask:
            self.mask_logit = nn.Parameter(
                torch.full((in_channels, 1, 1), 2.0)
            )

    def channel_mask(self) -> Optional[torch.Tensor]:
        if not self.use_channel_mask:
            return None
        return torch.sigmoid(self.mask_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_channel_mask:
            x = x * self.channel_mask()
        return self.conv(x)


class ResNetWithNPD(nn.Module):
    """Insert a learnable plug-in after layer4 of a ResNet backbone.

    Supported backbones:
      * CIFAR-style ResNet with a ``linear`` classifier and 4x4 pooling.
      * torchvision-style ResNet with an ``fc`` classifier and avgpool module.

    The backbone and classifier can be frozen while the plug-in is optimized.
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int = 10,
        plug_position: str = "layer4",
        use_channel_mask: bool = False,
    ) -> None:
        super().__init__()

        if plug_position not in ("layer4", "fc"):
            raise ValueError(
                f"Unsupported plug_position {plug_position!r}; "
                "supported positions are 'layer4' and 'fc'."
            )

        self.base_model = base_model
