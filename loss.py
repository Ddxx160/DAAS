# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""Loss functions used by DAAS training."""

from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch import nn


class FocalLoss(nn.Module):
    """Multi-class focal loss for dense segmentation.

    The training pipeline passes class probabilities to this loss. If raw logits
    are used, provide an activation through ``apply_nonlin`` before computing
    the loss.
    """

    def __init__(
        self,
        apply_nonlin=None,
        alpha: Optional[Union[Sequence[float], float]] = None,
        gamma: float = 2.0,
        balance_index: int = 0,
        smooth: float = 1e-5,
        size_average: bool = True,
    ):
        super().__init__()
        if smooth < 0 or smooth > 1.0:
            raise ValueError('smooth value should be in [0, 1]')
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

    def forward(self, logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)

        num_class = logit.shape[1]
        if logit.dim() > 2:
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))

        target = torch.squeeze(target, 1).view(-1, 1)
        alpha = self._build_alpha(num_class, logit.device)

        idx = target.long()
        one_hot_key = torch.zeros(target.size(0), num_class, device=logit.device)
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key,
                self.smooth / max(num_class - 1, 1),
                1.0 - self.smooth,
            )

        prob = logit.clamp_min(self.smooth)
        pt = (one_hot_key * prob).sum(1).clamp_min(self.smooth)
        logpt = pt.log()
        alpha = alpha[idx].squeeze()
        loss = -alpha * torch.pow(1 - pt, self.gamma) * logpt

        if self.size_average:
            return loss.mean()
        return loss.sum()

    def _build_alpha(self, num_class: int, device: torch.device) -> torch.Tensor:
        alpha = self.alpha
        if alpha is None:
            return torch.ones(num_class, 1, device=device)
        if isinstance(alpha, (list, tuple, np.ndarray)):
            alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32, device=device).view(num_class, 1)
            return alpha_tensor / alpha_tensor.sum()
        if isinstance(alpha, float):
            alpha_tensor = torch.ones(num_class, 1, device=device) * (1 - alpha)
            alpha_tensor[self.balance_index] = alpha
            return alpha_tensor
        raise TypeError('Not support alpha type')


class BinaryDiceLoss(nn.Module):
    """Binary Dice loss for sparse anomaly masks."""

    def __init__(self, smooth: float = 1.0, target_scale: float = 5.0):
        super().__init__()
        self.smooth = smooth
        self.target_scale = target_scale

    def forward(self, input: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        batch_size = targets.size(0)
        input_flat = input.reshape(batch_size, -1)
        targets_flat = targets.reshape(batch_size, -1) * self.target_scale
        intersection = input_flat * targets_flat
        dice = (2 * intersection.sum(1) + self.smooth) / (
            input_flat.sum(1) + targets_flat.sum(1) + self.smooth
        )
        return 1 - dice.mean()
