"""Learning-rate schedulers: cosine, cosine + warmup, and OneCycle.

The factory returns a tuple ``(scheduler, step_granularity)`` where
``step_granularity`` is either ``"epoch"`` or ``"step"`` so the engine knows
when to call ``scheduler.step()``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, OneCycleLR


class CosineWarmupScheduler(LRScheduler):
    """Linear warmup followed by cosine annealing to ``min_lr``.

    Steps once per epoch. During the first ``warmup_epochs`` the LR ramps
    linearly from 0 to the optimizer's base LR; afterwards it follows a cosine
    decay down to ``min_lr`` at the final epoch.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_epochs = max(0, warmup_epochs)
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        epoch = self.last_epoch
        lrs = []
        for base_lr in self.base_lrs:
            if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
                lr = base_lr * float(epoch + 1) / float(self.warmup_epochs)
            else:
                progress = (epoch - self.warmup_epochs) / max(
                    1, self.max_epochs - self.warmup_epochs
                )
                progress = min(1.0, max(0.0, progress))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                lr = self.min_lr + (base_lr - self.min_lr) * cosine
            lrs.append(lr)
        return lrs


def build_scheduler(
    optimizer: Optimizer,
    scheduler_cfg: Dict[str, Any],
    epochs: int,
    steps_per_epoch: int,
) -> Tuple[LRScheduler, str]:
    """Construct a scheduler from the config ``scheduler`` section.

    Args:
        optimizer: The optimizer to schedule.
        scheduler_cfg: The ``scheduler`` sub-dictionary of the config.
        epochs: Total number of training epochs.
        steps_per_epoch: Optimizer steps per epoch (needed for OneCycle).

    Returns:
        ``(scheduler, granularity)`` where granularity is "epoch" or "step".
    """
    name = scheduler_cfg["name"].lower()
    min_lr = scheduler_cfg.get("min_lr", 1e-6)

    if name == "cosine_warmup":
        scheduler = CosineWarmupScheduler(
            optimizer,
            warmup_epochs=scheduler_cfg.get("warmup_epochs", 0),
            max_epochs=epochs,
            min_lr=min_lr,
        )
        return scheduler, "epoch"

    if name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )
        return scheduler, "epoch"

    if name == "onecycle":
        max_lr = scheduler_cfg.get("onecycle_max_lr", 3e-4)
        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=max(1, steps_per_epoch),
        )
        return scheduler, "step"

    raise ValueError(
        f"Unknown scheduler '{name}'. Expected cosine_warmup|cosine|onecycle."
    )
