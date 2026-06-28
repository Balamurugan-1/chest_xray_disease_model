"""Loss functions for multi-label classification under heavy class imbalance.

All losses operate on raw logits (``BxC``) and float targets (``BxC`` in
{0, 1}) and are selectable from the YAML config via :func:`build_loss`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """BCEWithLogitsLoss with optional per-class positive weighting."""

    def __init__(self, pos_weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pos_weight = self.pos_weight
        if pos_weight is not None:
            pos_weight = pos_weight.to(logits.device)
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction="mean"
        )


class FocalLoss(nn.Module):
    """Multi-label focal loss (Lin et al., 2017).

    Down-weights well-classified examples so training focuses on hard,
    typically minority-class, samples.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_term = (1.0 - p_t).pow(self.gamma)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * focal_term * bce
        return loss.mean()


class AsymmetricLoss(nn.Module):
    """Asymmetric loss for multi-label classification (Ben-Baruch et al., 2020).

    Applies different focusing parameters to positive and negative samples and
    optionally clips easy negatives via probability shifting.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_pos = probs
        probs_neg = 1.0 - probs

        if self.clip > 0:
            probs_neg = (probs_neg + self.clip).clamp(max=1.0)

        loss_pos = targets * torch.log(probs_pos.clamp(min=self.eps))
        loss_neg = (1.0 - targets) * torch.log(probs_neg.clamp(min=self.eps))
        loss = loss_pos + loss_neg

        pt_pos = probs_pos * targets
        pt_neg = probs_neg * (1.0 - targets)
        pt = pt_pos + pt_neg
        gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
        focusing = (1.0 - pt).pow(gamma)
        loss = loss * focusing
        return -loss.mean()


def build_loss(
    loss_cfg: Dict[str, Any], pos_weight: Optional[torch.Tensor] = None
) -> nn.Module:
    """Construct a loss module from the config ``loss`` section.

    Args:
        loss_cfg: The ``loss`` sub-dictionary of the YAML config.
        pos_weight: Optional per-class positive weights (used by weighted BCE).
    """
    name = loss_cfg["name"].lower()
    if name == "weighted_bce":
        weight = pos_weight if loss_cfg.get("use_pos_weight", True) else None
        return WeightedBCELoss(pos_weight=weight)
    if name == "focal":
        return FocalLoss(
            gamma=loss_cfg.get("focal_gamma", 2.0),
            alpha=loss_cfg.get("focal_alpha", 0.25),
        )
    if name == "asymmetric":
        return AsymmetricLoss(
            gamma_neg=loss_cfg.get("asl_gamma_neg", 4.0),
            gamma_pos=loss_cfg.get("asl_gamma_pos", 1.0),
            clip=loss_cfg.get("asl_clip", 0.05),
        )
    raise ValueError(f"Unknown loss '{name}'. Expected weighted_bce|focal|asymmetric.")
